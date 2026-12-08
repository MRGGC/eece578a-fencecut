#!/usr/bin/env python3
"""Recompute `clean_sass` of every variant in results/p9-variants.json with the current
fencecut/sassclean.py, from the SASS files already built (build/p9/<kernel>/<name>.sass against the
kernel's baseline, build/p9/<kernel>/<baseline>.sass). Light: no ptxas, nothing rebuilt; only the
`clean_sass` fields are rewritten. Prints the class counts and every variant whose class changed.

    .venv/bin/python scripts/p9_reclass.py [--dry]

Register counts come from the manifest (`regs`), spill bytes from the old `clean_sass.detail`
(recorded for every non-clean variant); a variant whose spills were not recorded is compared on
registers only. `edit_changes_branches` as scripts/p9_variants.py sets it (the statement diff split
an edge, added a trampoline or retargeted a branch, or the dc guard).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

F = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F))
from fencecut import sassclean  # noqa: E402

MANIFEST = F / "results/p9-variants.json"


def sass_of(kernel: str, name: str) -> dict:
    return sassclean.parse_raw((F / "build/p9" / kernel / f"{name}.sass").read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="print only, do not rewrite the manifest")
    args = ap.parse_args(argv)
    data = json.loads(MANIFEST.read_text())
    counts, changed = Counter(), []
    for k in data["kernels"]:
        base_v = k["variants"][0]
        base = sass_of(k["kernel"], base_v["name"])
        base_spills = None
        for v in k["variants"]:
            sp = ((v.get("clean_sass") or {}).get("detail") or {}).get("spills")
            if sp:
                base_spills = tuple(sp[0])
                break
        for v in k["variants"]:
            old = v.get("clean_sass")
            if old is None or v.get("cubin") is None:
                continue
            raw = sass_of(k["kernel"], v["name"])
            c = sassclean.compare(base, raw)
            sp = (old.get("detail") or {}).get("spills")
            spills = (tuple(sp[0]), tuple(sp[1])) if sp else (
                (base_spills, base_spills) if base_spills is not None else None)
            d = v.get("diff") or {}
            moves = bool(d.get("split") or d.get("trampolines") or d.get("retargeted")
                         or (v.get("dose") or {}).get("guard"))
            sassclean.classify(c, base, raw, regs=(base_v["regs"], v["regs"]), spills=spills,
                               edit_changes_branches=moves)
            new = {"stream": c["stream"], "control": c["control"], "diff": c["diff"], "class": c["class"],
                   "detail": c["detail"], "control_diff": c["control_diff"]}
            if (new["stream"], new["diff"]) != (old["stream"], old["diff"]):
                print(f"WARNING {k['kernel']} {v['name']}: stream/diff differ from the build "
                      f"({old['stream']}/{old['diff']} -> {new['stream']}/{new['diff']})")
            if old.get("class") != new["class"]:
                changed.append((k["kernel"], v["name"], old.get("class"), new["class"]))
            v["clean_sass"] = new
            counts[new["class"]] += 1
    print("classes:", dict(counts))
    for kern, name, a, b in changed:
        print(f"  {kern} {name}: {a} -> {b}")
    if not args.dry:
        MANIFEST.write_text(json.dumps(data, indent=1) + "\n")
        print(f"rewrote {MANIFEST.relative_to(F)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
