#!/usr/bin/env python3
"""Gate 1f: is TileLang #3529's WAR window present in the sm_90a SASS of the exact cubins we ship?

    .venv/bin/python stress/p11/hopper_war/sass3529.py

Reads build/stress/p11/hopper_war/i3529/sass/{none,fenced,direct.fast,precise}.sass (cuobjdump -sass of
the cubins in cubin/). For the consumer's plain arrive (SYNCS.ARRIVE.TRANS64.A1T0, the only one in the
kernel: mbarrier[(kk_1 % 3) + 3].arrive()), it lists the shared loads (LDS*) since the consumer's
preceding BAR.SYNC 0x3 (the __sync_thread_partial after the full-barrier wait) and whether each is still
pending at the arrive by scoreboard wait masks (sasswin.window), with the first use of its destination
register (the MUFU.EX2 / FMUL chain under fast math).

Gate (all must hold):
  G1 none: >= 1 stage load (X_s at +0x400.., R_s at +0x6400..) pending at the arrive (in-order rule,
     sasswin), at least one of them first used after the arrive, and no fence after the last load;
  G2 fenced: MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S between the last load and the arrive;
  G3 fenced has exactly none's instructions plus that one pair (multiset, branch targets masked). The
     order is NOT identical: the fence is a scheduling barrier, so ptxas moves the arrive below some of
     the FMUL/MUFU.EX2 that consume the loads; the moved blocks are listed (fenced_vs_none.moved) and
     sassclean's order comparison is reported, not gated;
  G4 direct.fast (TileLang's one-step nvcc command) has the same SASS as none (the two-step PTX build).
precise (no fast math) is reported for comparison: the issue says it is clean, so fewer or no pending
loads are expected. Writes i3529/sass_check.json and prints the windows.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sasswin  # noqa: E402
from sasswin import ROOT, sasslib  # noqa: E402
from fencecut import sassclean  # noqa: E402

B = ROOT / "build" / "stress" / "p11" / "hopper_war" / "i3529"
ARRIVE = "SYNCS.ARRIVE.TRANS64.A1T0"
KERNEL = "exp_sum_kernel"


def stage_load(text: str) -> str:
    """Which buffer a load reads (dynamic smem: M_s +0, X_s +0x400 = 1024, R_s +0x6400 = 25600; .cu lines
    22-25). M_s is addressed from the uniform smem base (`[Rn+URk+imm]`, imm = 4*(2*i_1 - 2)); X_s and R_s
    from a per-stage register base with the buffer offset in the immediate."""
    m = re.search(r"\[(R\d+)(\+UR\d+)?(?:\+(-?0x[0-9a-f]+))?\]", text)
    if not m:
        return "?"
    off = int(m.group(3), 16) if m.group(3) else 0
    if m.group(2):
        return "M_s"
    return "R_s" if off >= 0x6400 else "X_s" if off >= 0x400 else "M_s"


def consumer_window(insns) -> dict:
    arrives = [k for k, i in enumerate(insns) if i.op == ARRIVE]
    assert len(arrives) == 1, [insns[k].text for k in arrives]
    k = arrives[0]
    w = sasswin.window(insns, k, stop_ops=("BAR.SYNC", "SYNCS.PHASECHK"))
    for r in w["loads"]:
        r["buffer"] = stage_load(r["text"])
    return w


def main() -> int:
    sass = {arm: sasslib.parse_sass((B / "sass" / f"{arm}.sass").read_text())[KERNEL]
            for arm in ("none", "fenced", "direct.fast", "precise")}
    raw = {arm: sassclean.parse_raw((B / "sass" / f"{arm}.sass").read_text()) for arm in ("none", "fenced", "direct.fast")}
    report: dict = {"cubins": {arm: hashlib.sha256((B / "cubin" / f"{arm}.cubin").read_bytes()).hexdigest()
                               for arm in sass}, "windows": {}}
    for arm, insns in sass.items():
        w = consumer_window(insns)
        report["windows"][arm] = w
        print(f"== {arm}")
        print(sasswin.fmt(w))
        by_buf = {}
        for r in w["loads"]:
            if r["pending_inorder"]:
                by_buf[r["buffer"]] = by_buf.get(r["buffer"], 0) + 1
        stage = [r for r in w["loads"] if r["pending_inorder"] and r["buffer"] in ("X_s", "R_s")]
        k = next(i for i, x in enumerate(insns) if x.op == ARRIVE)
        nxt = next((i for i in range(k + 1, len(insns)) if insns[i].op.startswith("SYNCS.PHASECHK")), len(insns))
        mufu_before = sum(1 for i in insns[:k] if i.op == "MUFU.EX2" and i.addr >= w["window_start"])
        mufu_after = sum(1 for i in insns[k + 1:nxt] if i.op == "MUFU.EX2")
        w["pending_by_buffer"] = by_buf
        w["stage_pending"] = len(stage)
        w["stage_pending_used_after_arrive"] = sum(1 for r in stage if r["first_use"] and r["first_use"]["after_arrive"])
        w["mufu_ex2"] = {"window_before_arrive": mufu_before, "after_arrive_to_next_wait": mufu_after}
        print(f"   pending (in order) by buffer: {by_buf}; stage loads pending whose first use is after the arrive: "
              f"{w['stage_pending_used_after_arrive']}; MUFU.EX2 before/after the arrive: {mufu_before}/{mufu_after}")
    n, f = report["windows"]["none"], report["windows"]["fenced"]
    multiset = sasswin.fence_only_multiset(sass["none"], sass["fenced"])
    direct_same = sassclean.digest(raw["none"]) == sassclean.digest(raw["direct.fast"])
    gate = {
        "G1_none_window": n["stage_pending"] >= 1 and n["stage_pending_used_after_arrive"] >= 1
                          and not n["fence_after_last_load"],
        "G2_fenced_closed": f["fence_after_last_load"],
        "G3_fenced_only_fence": multiset["ok"],
        "G4_direct_equals_two_step": direct_same,
    }
    clean = sassclean.compare(raw["none"], raw["fenced"])
    report["fenced_vs_none"] = {"multiset": multiset,
                                "sassclean_order": {k: clean[k] for k in ("stream", "control", "diff", "control_diff", "pairs")}}
    report["gate"] = gate
    report["pass"] = all(gate.values())
    print("== gate", json.dumps(gate), "PASS" if report["pass"] else "FAIL")
    print("   fenced vs none:", json.dumps(report["fenced_vs_none"]))
    (B / "sass_check.json").write_text(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
