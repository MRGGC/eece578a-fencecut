#!/usr/bin/env python3
"""SASS gates for J1's twin, its condition-X traffic kernel, the co-residency pilot and the litmus anchor.

    .venv/bin/python stress/p11/hopper_war/sass_twin.py      # -> build/stress/p11/hopper_war/twin/sass_check.json

Twin (twin/war_ldsm.sass), for each timing (tight, rotary) and NLD (4, 8); the consumer's lane-0 release is the
kernel's only SYNCS.ARRIVE.TRANS64.A1T0 (the producer's are .ART0 / plain):
  T1 none: every LDSM of the iteration pending at the arrive (pending_inorder == NLD == total), every first use
     after it, no fence in the window;
  T2 none: last pending LDSM -> arrive no longer than rotary's (instructions AND stall cycles), against agent A's
     build/stress/p11/static/rotary_window.json (NLD 4 vs rotary_template<64>, NLD 8 vs <128>);
  T3 fenced: MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S between the last LDSM and the arrive;
  T4 fenced = none + exactly that pair, as multisets of opcodes (NOP padding ignored): ptxas allocates a few
     index-math registers differently around the fence, so the texts differ (reported: fenced_vs_none, the
     text multiset of sasswin.fence_only_multiset), the opcodes do not;
  T5 the producer path (rotary timing: the empty-barrier test_wait PHASECHK -> first UTMALDG; tight: the
     TRYWAIT -> first UTMALDG) is the same in none and fenced (instruction texts in order).
Reported, not gated: the producer path's length against rotary's and the derived `prod_delay` (cycles), the
static stall-cycle shortfall, which comp_twin pads with a clock64 spin (rotary timing only).
Traffic (twin/traffic.sass, pilot/pilot_rotary.sass):
  X1 traffic_s uses <= 8 registers in both (cuobjdump -res-usage);
  X2 the pilot's rotary_template<64>/<128> SASS is identical (sassclean stream + control) to P3's shipped binary
     (build/stress/tk_rotary/rotary_stress.sass), so the pilot measures the kernel P3 tested.
Litmus anchor (litmus/build/sm_90a/{war,util}.cubin):
  A1 byte-identical to tma-litmus's sm_90a war/util cubins (both listed in its build/manifest.json), and war's
     entry in tma-litmus/build/sass_check.json (keyed by cubin sha256) passes (util has no litmus kernels).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sasswin  # noqa: E402
from sasswin import ROOT, sasslib  # noqa: E402
from fencecut import sassclean  # noqa: E402

B = ROOT / "build" / "stress" / "p11" / "hopper_war"
L = (ROOT / ".." / ".." / ".." / "CPSC_521" / "project" / "tma-litmus").resolve()
ROTARY = ROOT / "build" / "stress" / "p11" / "static" / "rotary_window.json"
P3_SASS = ROOT / "build" / "stress" / "tk_rotary" / "rotary_stress.sass"
ARRIVE = "SYNCS.ARRIVE.TRANS64.A1T0"
ROT_KERNEL = "_ZN7kittens9prototype4lcsf6kernelI15rotary_templateILi{d}EEEEvNT_6layout7globalsE"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stall(insns, a: int, b: int) -> int:
    return sum(insns[m].ctrl.stall for m in range(a, b))


def producer_path(insns, timing: str) -> dict:
    """The producer's wait -> first UTMALDG (instructions, stall cycles, texts)."""
    u = next(i for i, x in enumerate(insns) if x.op.startswith("UTMALDG"))
    if timing == "rotary":
        # lcsf's poll: test_wait(outputs) then test_wait(empty) (the second PHASECHK before the NANOSLEEP)
        w = max(i for i in range(u) if insns[i].op == "SYNCS.PHASECHK.TRANS64")
    else:
        w = max(i for i in range(u) if insns[i].op == "SYNCS.PHASECHK.TRANS64.TRYWAIT")
    return {"wait_addr": hex(insns[w].addr), "utmaldg_addr": hex(insns[u].addr), "instructions": u - w,
            "stall_cycles": stall(insns, w, u), "texts": [sasswin.norm(insns[m])[0] for m in range(w, u + 1)]}


def op_multiset(a, b) -> dict:
    """b's opcodes == a's plus MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S (NOPs ignored)."""
    ca = Counter(i.op for i in a if i.op != "NOP")
    cb = Counter(i.op for i in b if i.op != "NOP")
    extra, missing = cb - ca, ca - cb
    return {"ok": dict(extra) == {"MEMBAR.ALL.CTA": 1, "FENCE.VIEW.ASYNC.S": 1} and not missing,
            "extra_ops": dict(extra), "missing_ops": dict(missing)}


def twin_gate(sass: dict, rot: dict) -> dict:
    out = {}
    for timing in ("tight", "rotary"):
        for nld in (4, 8):
            r = rot[64 if nld == 4 else 128]
            rec = {"rotary_ref": {"template": r["template"], "pending_ldsm": r["pending_ldsm"],
                                  "ldsm_total": r["ldsm_total"],
                                  "last_pending_to_arrive_instrs": r["last_pending_to_arrive_instrs"],
                                  "last_pending_to_arrive_stall_cycles": r["last_pending_to_arrive_stall_cycles"],
                                  "producer_wait_to_utmaldg_instrs": r["producer_wait_to_utmaldg_instrs"],
                                  "producer_wait_to_utmaldg_stall_cycles": r["producer_wait_to_utmaldg_stall_cycles"]}}
            for arm in ("none", "fenced"):
                insns = sass[f"war_ldsm_{timing}_{arm}_{nld}"]
                ks = [i for i, x in enumerate(insns) if x.op == ARRIVE]
                assert len(ks) == 1, (timing, arm, nld, [insns[i].text for i in ks])
                w = sasswin.window(insns, ks[0], stop_ops=("SYNCS.PHASECHK", "BAR.SYNC"))
                w["used_after_arrive"] = sum(1 for x in w["loads"] if x["first_use"] and x["first_use"]["after_arrive"])
                pp = producer_path(insns, timing)
                rec[arm] = {"window": w, "producer": {k: v for k, v in pp.items() if k != "texts"}, "_texts": pp["texts"]}
                print(f"== {timing} {arm} NLD={nld}")
                print(sasswin.fmt(w))
                print(f"   producer {pp['wait_addr']} -> UTMALDG {pp['utmaldg_addr']}: {pp['instructions']} instr, "
                      f"{pp['stall_cycles']} stall cycles")
            n, f = rec["none"]["window"], rec["fenced"]["window"]
            d = n.get("last_pending_to_arrive", {})
            ms = sasswin.fence_only_multiset(sass[f"war_ldsm_{timing}_none_{nld}"], sass[f"war_ldsm_{timing}_fenced_{nld}"])
            ops = op_multiset(sass[f"war_ldsm_{timing}_none_{nld}"], sass[f"war_ldsm_{timing}_fenced_{nld}"])
            rec["fenced_vs_none"] = {"opcodes": ops, "texts": {k: v for k, v in ms.items() if k != "moved"}
                                     | {"moved_blocks": len(ms["moved"])}}
            rec["gate"] = {
                "T1_all_pending": n["pending_inorder"] == nld == n["total"] and n["used_after_arrive"] == nld
                                  and not n["fences"],
                "T2_distance_le_rotary": bool(d) and d["instructions"] <= r["last_pending_to_arrive_instrs"]
                                         and d["stall_cycles"] <= r["last_pending_to_arrive_stall_cycles"],
                "T3_fenced_closed": f["fence_after_last_load"],
                "T4_fenced_only_fence": ops["ok"],
                "T5_producer_same": rec["none"]["_texts"] == rec["fenced"]["_texts"],
            }
            p = rec["none"]["producer"]
            rec["producer_vs_rotary"] = {
                "twin_instructions": p["instructions"], "twin_stall_cycles": p["stall_cycles"],
                "rotary_instructions": r["producer_wait_to_utmaldg_instrs"],
                "rotary_stall_cycles": r["producer_wait_to_utmaldg_stall_cycles"],
                "prod_delay_cycles": max(0, r["producer_wait_to_utmaldg_stall_cycles"] - p["stall_cycles"])
                if timing == "rotary" else 0}
            for arm in ("none", "fenced"):
                rec[arm].pop("_texts")
            rec["pass"] = all(rec["gate"].values())
            print(f"   gate {json.dumps(rec['gate'])} -> {'PASS' if rec['pass'] else 'FAIL'}; "
                  f"producer vs rotary {json.dumps(rec['producer_vs_rotary'])}")
            out[f"{timing}_{nld}"] = rec
    return out


def res_usage(binary: pathlib.Path) -> dict:
    txt = subprocess.run(["cuobjdump", "-res-usage", str(binary)], capture_output=True, text=True, check=True).stdout
    out, name = {}, None
    for line in txt.splitlines():
        m = re.search(r"Function ([^ :]+)", line)
        if m:
            name = m.group(1)
        m = re.search(r"REG:(\d+)", line)
        if m and name:
            out[name] = int(m.group(1))
    return out


def main() -> int:
    rot = {int(re.search(r"<(\d+)>", r["template"]).group(1)): r for r in json.loads(ROTARY.read_text())}
    sass = sasslib.parse_sass((B / "twin" / "war_ldsm.sass").read_text())
    report = {"cubins": {"twin/war_ldsm.cubin": sha(B / "twin" / "war_ldsm.cubin"),
                         "twin/traffic.cubin": sha(B / "twin" / "traffic.cubin"),
                         "pilot/pilot_rotary": sha(B / "pilot" / "pilot_rotary"),
                         "litmus/build/sm_90a/war.cubin": sha(B / "litmus" / "build" / "sm_90a" / "war.cubin"),
                         "litmus/build/sm_90a/util.cubin": sha(B / "litmus" / "build" / "sm_90a" / "util.cubin")},
                "rotary_window": str(ROTARY.relative_to(ROOT)), "rotary_window_sha256": sha(ROTARY)}
    report["twin"] = twin_gate(sass, rot)
    # traffic and pilot
    t_regs = res_usage(B / "twin" / "traffic.cubin").get("traffic_s")
    p_regs = res_usage(B / "pilot" / "pilot_rotary")
    a = sassclean.parse_raw(P3_SASS.read_text())
    b = sassclean.parse_raw((B / "pilot" / "pilot_rotary.sass").read_text())
    same = {}
    for d in (64, 128):
        n = ROT_KERNEL.format(d=d)
        c = sassclean.compare({n: a[n]}, {n: b[n]})
        same[d] = c["stream"] and c["control"]
    report["traffic"] = {"traffic_cubin_regs": t_regs, "pilot_traffic_regs": p_regs.get("traffic_s"),
                         "pilot_rotary_regs": {d: p_regs.get(ROT_KERNEL.format(d=d)) for d in (64, 128)},
                         "pilot_rotary_sass_equals_p3": same, "p3_sass": str(P3_SASS.relative_to(ROOT))}
    report["traffic"]["gate"] = {"X1_traffic_le_8_regs": t_regs is not None and t_regs <= 8
                                 and p_regs.get("traffic_s", 99) <= 8,
                                 "X2_pilot_rotary_equals_p3": all(same.values())}
    # litmus anchor
    lman = json.loads((L / "build" / "manifest.json").read_text())
    lsc = json.loads((L / "build" / "sass_check.json").read_text())
    want = {}
    for stem in ("war", "util"):
        want[stem] = sha(L / "build" / "sm_90a" / f"{stem}.cubin")
    in_manifest = {stem: want[stem] in json.dumps(lman) for stem in want}
    ours = {stem: sha(B / "litmus" / "build" / "sm_90a" / f"{stem}.cubin") for stem in want}
    war_pass = lsc["cubins"].get(want["war"], {}).get("pass")
    report["litmus"] = {"ours": ours, "tma_litmus": want, "in_tma_litmus_manifest": in_manifest,
                        "tma_litmus_sass_check_war_pass": war_pass,
                        "tma_litmus_sass_check_checker_version": lsc.get("checker_version"),
                        "gate": {"A1_identical_and_checked": ours == want and all(in_manifest.values())
                                 and war_pass is True}}
    gates = {f"twin_{k}": v["pass"] for k, v in report["twin"].items()}
    gates.update(report["traffic"]["gate"])
    gates.update(report["litmus"]["gate"])
    report["gates"] = gates
    report["pass"] = all(gates.values())
    print("== traffic/pilot", json.dumps(report["traffic"]["gate"]), "litmus", json.dumps(report["litmus"]["gate"]))
    print("== all", "PASS" if report["pass"] else "FAIL", json.dumps(gates))
    (B / "twin" / "sass_check.json").write_text(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
