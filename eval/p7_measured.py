#!/usr/bin/env python3
"""P7 round 2, "measured = predicted" (`results/p7-prereg.md`, Round 2): a placed output, built with
one counter right before each of its proxy fences (`fencecut instrument --at-fences`), runs at a
round-1 shape. Each counter must equal the count the round-1 profile predicts for that fence
(the counter of its site in the profiling copy), exactly.

    .venv/bin/python eval/p7_measured.py CASES.json [--out results/p7-measured.json]

CASES.json: [{"key": "synthetic/fig2_none.sm_90a", "label": "repair/relaxed@single:it64_rare4",
              "sha256": <output ptx sha256>, "map": <at-fences MAP.json>,
              "profiles": [<at-fences profile json>, ...]}, ...]
`label` names one placement of results/profiled-place.jsonl (operation/mode[@training labels]); the
placement is re-run here (deterministic) to get its fences, and its output's sha256 must equal
`sha256`. Predicted per shape: the round-1 profile's count at each output fence's key
(dyncost.breakdown, per fence). Measured: the at-fences profile's counters. Compared: the total,
and the multiset of per-fence counts (an at-fences counter is identified by its output line, not by
its site, so fences are matched as multisets).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fencecut import dyncost, graph  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.place import place_module  # noqa: E402
from fencecut.profkeys import key_of_instr, key_of_site  # noqa: E402
from fencecut.ptx import parse  # noqa: E402

PROFILES = ROOT / "results/p7-profiles"


def parse_label(label: str):
    """'repair/relaxed@single:it64_rare4,union' -> ('repair', 'relaxed', ['single:it64_rare4', 'union'])."""
    head, _, train = label.partition("@")
    op, mode = head.split("/")
    return op, mode, (train.split(",") if train else None)


def training_shapes(labels: list[str], shapes: list[str]) -> list[str]:
    lab = labels[0]
    if lab == "union":
        return list(shapes)
    kind, _, s = lab.partition(":")
    if kind == "single":
        return [s]
    if kind == "loo":
        return [x for x in shapes if x != s]
    raise ValueError(f"unknown training label {lab}")


def predicted(key: str, label: str, sha: str) -> dict:
    """{shape: {"total": raw, "per_fence": sorted counts}} from the round-1 profiles."""
    suite, name = key.split("/")
    text = (ROOT / "corpus/out" / f"{key}.ptx").read_text()
    mod = parse(text)
    syms = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(syms[0]), set(syms[1]))) for f in mod.entries()]
    names = [fg.func.name for fg in graphs]
    d = PROFILES / suite / name
    every = dyncost.load_profiles(sorted(p for p in d.glob("*.json") if p.name != "MAP.json"),
                                  d / "MAP.json")
    shapes = [p.shape for p in every]
    op, mode, train = parse_label(label)
    opts = {"keep_unqualified": True} if op == "optimize" else {}
    if train:
        ts = training_shapes(train, shapes)
        weights = dyncost.training([p for p in every if p.shape in ts], names)
        out, results = place_module(mod, graphs, mode, op, milp=False, profile=weights,
                                    train_shapes=ts, **opts)
    else:
        out, results = place_module(mod, graphs, mode, op, **opts)
    data = out.encode() if isinstance(out, str) else out
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise ValueError(f"{key} {label}: re-placed output {got[:12]} != {sha[:12]}")
    by_entry = {r.entry: r for r in results}
    pred = {}
    for prof in every:
        per = []
        for fg in graphs:
            res = by_entry.get(fg.func.name)
            if res is None:
                continue
            fences = dyncost.output_fences(fg, res)
            counts = prof.entry_counts(fg.func.name)
            for part in dyncost.PARTS:
                for x in fences[part]:
                    k = key_of_site(fg, x) if part == "added" else key_of_instr(fg, x)
                    per.append(counts[k])
        pred[prof.shape] = {"total": sum(per), "per_fence": sorted(per), "tiles": prof.tiles}
    return pred


def measured(map_path: str, profile_paths: list[str]) -> dict:
    m = json.loads(pathlib.Path(map_path).read_text())
    sha = hashlib.sha256(pathlib.Path(map_path).read_bytes()).hexdigest()
    slots = [c["i"] for c in m["counters"]]
    out = {}
    for p in profile_paths:
        raw = json.loads(pathlib.Path(p).read_text())
        if raw.get("map_sha256") not in (None, sha):
            raise ValueError(f"{p}: taken with another map")
        per = [int(raw["counts"][i]) for i in slots]
        out[raw["shape"]["name"]] = {"total": sum(per), "per_fence": sorted(per),
                                     "check_ok": raw.get("check", {}).get("ok"),
                                     "varying": raw.get("varying", [])}
    return out


def compare(case: dict) -> dict:
    pred = predicted(case["key"], case["label"], case["sha256"])
    meas = measured(case["map"], case["profiles"])
    shapes = {}
    for s, mv in sorted(meas.items()):
        pv = pred.get(s)
        if pv is None:
            shapes[s] = {"ok": False, "why": "no round-1 profile for this shape", **mv}
            continue
        same = pv["per_fence"] == mv["per_fence"]
        diff = (collections.Counter(mv["per_fence"]) - collections.Counter(pv["per_fence"]),
                collections.Counter(pv["per_fence"]) - collections.Counter(mv["per_fence"]))
        shapes[s] = {"ok": same and bool(mv["check_ok"]), "predicted_total": pv["total"],
                     "measured_total": mv["total"], "fences": len(mv["per_fence"]),
                     "predicted_fences": len(pv["per_fence"]), "check_ok": mv["check_ok"],
                     "varying": mv["varying"],
                     "only_measured": dict(diff[0]), "only_predicted": dict(diff[1])}
    return {**{k: case[k] for k in ("key", "label", "sha256", "map")},
            "ok": bool(shapes) and all(v["ok"] for v in shapes.values()), "shapes": shapes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results/p7-measured.json")
    args = ap.parse_args(argv)
    res = [compare(c) for c in json.loads(args.cases.read_text())]
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    for r in res:
        print(f"{'OK ' if r['ok'] else 'BAD'} {r['key']} {r['label']}")
        for s, v in r["shapes"].items():
            print(f"     {s:18} measured {v.get('measured_total')} predicted {v.get('predicted_total')} "
                  f"fences {v.get('fences')}/{v.get('predicted_fences')} check {v.get('check_ok')}"
                  + ("" if v["ok"] else f"  only measured {v.get('only_measured')} only predicted {v.get('only_predicted')}"))
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
