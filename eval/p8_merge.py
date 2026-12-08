"""P8: merge partial `eval/bugcorpus.py` runs into one report (rows from separate processes).

    .venv/bin/python eval/p8_merge.py OUT_STEM PART.json [PART.json ...]

Used when one bug needs its own process (memory: B3's 285k/300k-line kernels, sm_90a/sm_100a).
Each part is a `<stem>.json` written by eval/bugcorpus.py (or, cells only, by
eval/p8_cells_streaming.py); their rows and not-evaluated lists are concatenated (a bug x arch row
present in two parts is an error) and written with bugcorpus.write_reports, so the tables are
computed by the frozen scorer's own summary code. Rows scored cells only (their `notes` say so)
have no changed set: in the markdown their "Changed set" and "Background" lines read "not
computed", and a line under the agreement table says that those bugs' extras are not counted.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from corpus.build_bugs import load_bugs  # noqa: E402
import bugcorpus  # noqa: E402


CELLS_ONLY = "cells only (eval/p8_cells_streaming.py"


def mark_cells_only(md: pathlib.Path, rows: list[dict]) -> None:
    """Say "not computed" where a cells-only row's changed set would be (the frozen writer prints
    "none" for an empty list)."""
    ids = sorted({r["bug"] for r in rows if any(CELLS_ONLY in n for n in r.get("notes", []))})
    if not ids:
        return
    lines = md.read_text().splitlines()
    current = None
    for i, line in enumerate(lines):
        if line.startswith("### "):
            current = line[4:].strip()
        if current in ids:
            if line == "Changed set: none.":
                lines[i] = "Changed set: not computed (cells only)."
            elif line.startswith("Background (findings in before and after):"):
                lines[i] = "Background (findings in before and after): not computed (cells only)."
        if line.startswith("Unpredicted extras: changed findings outside every site"):
            lines[i] = line + (f" **Not computed for {', '.join(ids)}** (scored cells only, by "
                               "eval/p8_cells_streaming.py): the extras and site changes of its group "
                               "exclude it.")
    md.write_text("\n".join(lines) + "\n")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.exit(__doc__)
    out, parts = pathlib.Path(argv[0]), [pathlib.Path(p) for p in argv[1:]]
    rows, not_eval, seen, inputs = [], [], set(), set()
    for p in parts:
        doc = json.loads(p.read_text())
        inputs.add(doc.get("inputs", ""))
        for r in doc["bugs"]:
            key = (r["bug"], r["arch"])
            if key in seen:
                sys.exit(f"duplicate row {key} in {p}")
            seen.add(key)
            rows.append(r)
        not_eval += doc["not_evaluated"]
    rows.sort(key=lambda r: (r["bug"], r["arch"]))
    scored = {r["bug"] for r in rows}
    not_eval = [n for n in not_eval if n.get("bug") not in scored]
    bugs = {bid: m.BUG for bid, m in load_bugs(sorted({r["bug"] for r in rows})).items()}
    note = "; ".join(sorted(i for i in inputs if i)) + f" (merged from {len(parts)} runs: " + \
        ", ".join(p.name for p in parts) + ")"
    bugcorpus.write_reports({"rows": rows, "not_evaluated": not_eval}, bugs, out.with_suffix(""), note)
    mark_cells_only(out.with_suffix(".md"), rows)
    print(f"{len(rows)} rows from {len(parts)} parts -> {out.with_suffix('.md')}, {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
