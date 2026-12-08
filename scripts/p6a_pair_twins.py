#!/usr/bin/env python3
"""P6a deviation D1: for every `__plc_pair` twin, does the twin's kept fence set close the litmus pair under the
relaxed reading (M*) alone, or under strict alone? Decided from the build (no hardware data).

    scripts/capped.sh -m 4G .venv/bin/python scripts/p6a_pair_twins.py   # -> results/litmus-hw-pair-twins.json

The builder (`pair_fences`) put a fence "on the pair" when replacing it opens the pair under the *union* of the
mode's readings and relaxed. A twin that stays closed under relaxed is then no placebo under the headline model:
eval/p6a_analyze.py reports such twins as an outcome, not a validity check."""
import json, sys, pathlib
F = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(F / "scripts"), str(F)]
import p6a_build as b
plan = json.load(open(F / "build/p6a/plan.json"))
outs = b.load_outputs()
texts = b.Texts()
from collections import defaultdict
by_alias = defaultdict(list)
for o in outs:
    if getattr(o, "alias_kernel", None): by_alias[o.alias_kernel].append(o)
rows = []
def walk(x):
    if isinstance(x, dict):
        if "pair" in x and isinstance(x.get("pair"), dict) and x["pair"].get("pair") is not None and x.get("twins"):
            rows.append(x)
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(plan)
seen = set()
result = []
for r in rows:
    name = r["name"]
    if name in seen: continue
    seen.add(name)
    pr = r["pair"]
    if not any(t.endswith("__plc_pair") for t in r["twins"]):
        continue
    pair = [int(j) for j in pr["pair"]]
    twin = None
    for o in by_alias.get(name, []):
        src = b.input_ptx(o.stem, o.arch)
        fn_out = texts.fn(o.ptx, o.entry)
        head, tail = b.header_and_tail(texts.module(src)[0])
        try:
            twin = b.with_acqrel(fn_out, pair); break
        except ValueError:
            continue
    if twin is None:
        print(name, "no member matches the recorded fence lines"); continue
    relaxed_open = b.pair_open(head, tail, twin, o.entry, o.family if hasattr(o, "family") else r.get("family"), ("relaxed",))[0]
    strict_open = b.pair_open(head, tail, twin, o.entry, o.family if hasattr(o, "family") else r.get("family"), ("strict",))[0]
    print(f"{o.arch} {name}: pair fences {pair}; twin open under relaxed={relaxed_open}, strict={strict_open}")
    result.append({"arch": o.arch, "function": name, "family": o.family if hasattr(o, "family") else r.get("family"),
                   "twin_row": r["row"] + "__plc_pair", "pair_fence_lines": pair,
                   "twin_open_relaxed": relaxed_open, "twin_open_strict": strict_open,
                   "placebo_under_relaxed": relaxed_open > 0})
out = F / "results/litmus-hw-pair-twins.json"
out.write_text(json.dumps(result, indent=1) + "\n")
print(f"{len(result)} pair twins; {sum(not x['placebo_under_relaxed'] for x in result)} closed under relaxed; wrote {out.relative_to(F)}")
