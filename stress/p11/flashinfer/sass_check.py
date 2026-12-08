#!/usr/bin/env python3
"""SASS gate of the C4 bundle (sm_100a cubins of the FlashInfer translation unit, per version).

    .venv/bin/python stress/p11/flashinfer/sass_check.py        # -> build/stress/p11/flashinfer/sass_check.json

Checks, on the exact cubins build.sh extracted (bin/<version>/msa.cubin; listings msa.sass and
msa.nvdisasm next to them):
  none (main)       every general instantiation the harness runs has the window: its only
                    FENCE.VIEW.ASYNC.S is ptxas's mbarrier-init fence (source line 797-799, executed
                    once before any operand store), there are no MEMBAR+FENCE proxy pairs, and each
                    operand hand-off barrier (bar 1 at 936/938, __syncthreads 997, bar 2 at 1068/1070,
                    __syncthreads 1131) has operand STS before it and no FENCE.VIEW.ASYNC between the
                    STS and the barrier, nor before the UTCQMMA that follows.
  patched           against main: the pinned functions are identical (sassclean stream), every general
                    function gains exactly 4 MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S pairs and is
                    sassclean class `clean` or `local` (pairs removed: the same instruction multiset,
                    order only; the edit adds no other instruction), with the same register count.
  pos (before)      the pinned split-1 instantiation has no proxy pair;
  pos_fixed (main)  it has #6138's 4 pairs.
Exit 1 if any gate fails. The JSON records the cubin sha256s the gate was run on.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from fencecut import sassclean, sasslib  # noqa: E402

BUILD = ROOT / "build" / "stress" / "p11" / "flashinfer"
BIN = BUILD / "bin"
NS = "_ZN10flashinfer16msa_decode_nvfp4"
# the instantiations the shapes reach (STATIC.md, routing)
GENERAL = {
    "g64/g128 (split 1)": NS + "7general32kernel_msa_decode_nvfp4_kv_pagedILi1ELb1ELb0ELb1EEEv",
    "b32 (split 2)": NS + "7general32kernel_msa_decode_nvfp4_kv_pagedILi2ELb1ELb0ELb1EEEv",
    "b16 (split 4)": NS + "7general32kernel_msa_decode_nvfp4_kv_pagedILi4ELb1ELb0ELb1EEEv",
}
PINNED = NS + "6pinned39kernel_msa_decode_nvfp4_kv_paged_pinnedILi1ELi4ELb1ELb0EEEv"
FILE = "msa_decode_nvfp4_specialized.cu"
# main's source lines (the patched file's are shifted; it is checked by the clean comparison)
OPERAND_STORE_LINES = {746: "K/V tile (store_batch)", 747: "K/V tile (store_batch)", 931: "Q", 1059: "P"}
HANDOFF_LINES = {936: "bar.sync 1 (warp 0, Q/K)", 938: "bar.arrive 1 (Q/K)", 997: "__syncthreads (V)",
                 1068: "bar.sync 2 (P)", 1070: "bar.arrive 2 (P)", 1131: "__syncthreads (next K)"}
# ptxas's own FENCE.VIEW.ASYNC.S at the mbarrier init: innermost frame mbarrier_init (339-341) or
# the call site 797-799. FENCE.VIEW.ASYNC.T is the tcgen05.wait::st TMEM fence (not a smem proxy fence).
INIT_FENCE_LINES = set(range(339, 342)) | set(range(796, 800))
HANDOFF_GROUPS = ((936, 938), (997,), (1068, 1070), (1131,))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def one(funcs: dict, prefix: str) -> str:
    names = [n for n in funcs if n.startswith(prefix)]
    if len(names) != 1:
        raise SystemExit(f"expected one function {prefix}..., found {len(names)}")
    return names[0]


def lines_of(ins) -> list[int]:
    return [f.line for f in ins.frames if f.path.endswith(FILE)]


def regs(cubin: pathlib.Path) -> dict[str, int]:
    text = subprocess.run([str(ROOT / "scripts" / "capped.sh"), "-m", "2G", "cuobjdump", "-res-usage", str(cubin)],
                          capture_output=True, text=True, check=True).stdout
    out, cur = {}, None
    for line in text.splitlines():
        m = re.search(r"Function (\S+):", line)
        if m:
            cur = m.group(1)
        m = re.search(r"REG:(\d+)", line)
        if m and cur:
            out[cur] = int(m.group(1))
    return out


def window(insns) -> dict:
    """Straight-line (address order) walk of one function of `none`: for every hand-off barrier, the
    operand STS since the previous barrier and the FENCE.VIEW.ASYNC between them; and every proxy fence
    with its source lines."""
    fences = [{"addr": hex(i.addr), "op": i.op, "lines": lines_of(i)} for i in insns if i.op.startswith("FENCE.VIEW.ASYNC.S")]
    handoffs, since_bar, fence_since = [], [], []
    for i in insns:
        ls = lines_of(i)
        if i.op.startswith("STS") and any(l in OPERAND_STORE_LINES for l in ls):
            since_bar.append(i)
        elif i.op.startswith("FENCE.VIEW.ASYNC.S") and since_bar:
            fence_since.append(i)
        elif i.op.startswith(("BAR.SYNC", "BAR.ARV")):
            hl = [l for l in ls if l in HANDOFF_LINES]
            if hl:
                handoffs.append({"addr": hex(i.addr), "text": i.text, "line": hl[0], "what": HANDOFF_LINES[hl[0]],
                                 "operand_sts_before": len(since_bar),
                                 "operand_sts_lines": sorted({l for s in since_bar for l in lines_of(s)
                                                              if l in OPERAND_STORE_LINES or l > 900}),
                                 "fence_between": len(fence_since)})
            since_bar, fence_since = [], []
    mma = [i for i in insns if i.op.startswith("UTC") and "MMA" in i.op]
    return {"fences": fences, "handoffs": handoffs, "mma": len(mma),
            "mma_lines": sorted({l for i in mma for l in lines_of(i)})}


def main() -> int:
    vers = ("before", "main", "patched")
    cub = {v: BIN / v / "msa.cubin" for v in vers}
    raw = {v: sassclean.parse_raw((BIN / v / "msa.sass").read_text()) for v in vers}
    gates, rec = {}, {"cubins": {v: sha(cub[v]) for v in vers},
                      "listings": {v: {"sass": sha(BIN / v / "msa.sass"), "nvdisasm": sha(BIN / v / "msa.nvdisasm")}
                                   for v in vers}}
    nvd = sasslib.parse_nvdisasm((BIN / "main" / "msa.nvdisasm").read_text())
    rg = {v: regs(cub[v]) for v in ("main", "patched")}

    # none: the window
    rec["none"] = {}
    for label, prefix in GENERAL.items():
        name = one(raw["main"], prefix)
        w = window(nvd[name])
        w["proxy_pairs"] = sassclean.fence_pairs(raw["main"], name)
        stray = [f for f in w["fences"] if not any(l in INIT_FENCE_LINES for l in f["lines"])]
        # each hand-off (a bar.sync/bar.arrive pair counts once) has operand stores and no fence
        groups = {g: sum(h["operand_sts_before"] for h in w["handoffs"] if h["line"] in g) for g in HANDOFF_GROUPS}
        w["handoff_groups"] = {"/".join(map(str, g)): n for g, n in groups.items()}
        ok = (w["proxy_pairs"] == 0 and not stray and len(w["fences"]) == 1 and w["mma"] == 16
              and all(n > 0 for n in groups.values())
              and all(h["fence_between"] == 0 for h in w["handoffs"]))
        w["function"] = name
        rec["none"][label] = w
        gates[f"none window: {label}"] = ok

    # patched: only the fence
    rec["patched"] = {}
    for name in sorted(raw["main"]):
        a, b = {name: raw["main"][name]}, {name: raw["patched"].get(name, [])}
        r = sassclean.compare(a, b)
        f = r["functions"].get(name, {})
        general = "7general" in name
        if general:
            c = sassclean.classify(r, a, b, regs=(rg["main"].get(name), rg["patched"].get(name)))
            ok = c["class"] in ("clean", "local") and f["pairs"] == [0, 4]
            rec["patched"][name] = {"class": c["class"], "pairs": f["pairs"], "diff": f["diff"],
                                    "control_diff": f["control_diff"], "insns": f["insns"],
                                    "regs": [rg["main"].get(name), rg["patched"].get(name)],
                                    "detail": c.get("detail")}
            if any(name.startswith(p) for p in GENERAL.values()):
                gates[f"patched only adds the fence: {name[len(NS):len(NS) + 60]}"] = ok
            else:
                gates.setdefault("patched only adds the fence: other general instantiations", True)
                gates["patched only adds the fence: other general instantiations"] &= \
                    c["class"] in ("clean", "local", "rename") and f["pairs"] == [0, 4]
        else:
            rec["patched"][name] = {"stream": f.get("stream"), "control": f.get("control")}
            gates.setdefault("patched: pinned functions identical to main", True)
            gates["patched: pinned functions identical to main"] &= bool(f.get("stream") and f.get("control"))

    # pos / pos_fixed
    pb, pm = one(raw["before"], PINNED), one(raw["main"], PINNED)
    rec["pinned_split1"] = {"function": pm, "pairs_before": sassclean.fence_pairs(raw["before"], pb),
                            "pairs_main": sassclean.fence_pairs(raw["main"], pm)}
    gates["pos (before) pinned split-1 has no proxy fence"] = rec["pinned_split1"]["pairs_before"] == 0
    gates["pos_fixed (main) pinned split-1 has #6138's 4 fences"] = rec["pinned_split1"]["pairs_main"] == 4
    rec["gates"] = gates
    rec["pass"] = all(gates.values())
    (BUILD / "sass_check.json").write_text(json.dumps(rec, indent=1))
    for k, v in gates.items():
        print(("PASS " if v else "FAIL ") + k)
    for label, w in rec["none"].items():
        print(f"  none {label}: mma {w['mma']} at lines {w['mma_lines']}; fences {w['fences']}")
        for h in w["handoffs"]:
            print(f"    {h['addr']} {h['what']:28s} operand STS before: {h['operand_sts_before']:3d} "
                  f"{h['operand_sts_lines']}  fence between: {h['fence_between']}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
