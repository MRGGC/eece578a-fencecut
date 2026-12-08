#!/usr/bin/env python3
"""Count the proxy-relevant instructions in every kernel of the corpus.

    python3 corpus/inventory.py                    # table of every suite
    python3 corpus/inventory.py cutlass --entries  # one row per kernel entry
    python3 corpus/inventory.py --json results/corpus-inventory.json

Columns:
  smem_st   generic writes to shared memory (st.shared, stmatrix, atom/red.shared)
  smem_ld   generic reads of shared memory (ld.shared, ldmatrix)
  tma_ld    TMA loads (cp.async.bulk[.tensor] ... shared ... global)
  tma_st    TMA stores (cp.async.bulk[.tensor] global ... shared)
  cp_async  non-bulk cp.async
  wgmma     wgmma.mma_async
  tc05      tcgen05.mma / tcgen05.cp
  fence     fence.proxy.async (any form)
  cluster   instructions with a cluster scope (.shared::cluster, barrier.cluster, multicast, cta_group::2)
The counts are textual, per instruction, with no data flow: generic accesses through a generic
address are not counted (the classifier in fencecut/classify.py handles those).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.ptx import parse_file  # noqa: E402

COLUMNS = ["smem_st", "smem_ld", "tma_ld", "tma_st", "cp_async", "wgmma", "tc05", "fence", "cluster"]


def kind(op: str) -> list[str]:
    parts = op.split(".")
    base = parts[0]
    shared = any(p.startswith("shared") for p in parts)
    kinds = []
    if base in ("st", "atom", "red") and shared or base == "stmatrix":
        kinds.append("smem_st")
    elif base == "ld" and shared or base == "ldmatrix":
        kinds.append("smem_ld")
    elif op.startswith("cp.async.bulk") and "global" in parts and shared:
        to_shared = parts.index("global") > next(i for i, p in enumerate(parts) if p.startswith("shared"))
        kinds.append("tma_ld" if to_shared else "tma_st")
    elif op.startswith("cp.async.") and parts[2] in ("ca", "cg"):
        kinds.append("cp_async")
    elif op.startswith("wgmma.mma_async"):
        kinds.append("wgmma")
    elif op.startswith(("tcgen05.mma", "tcgen05.cp")):
        kinds.append("tc05")
    elif op.startswith("fence.proxy.async"):
        kinds.append("fence")
    if ("shared::cluster" in op or op.startswith("barrier.cluster") or "multicast" in op
            or "cta_group::2" in op):
        kinds.append("cluster")
    return kinds


def count(path: pathlib.Path) -> dict[str, dict[str, int]]:
    """Counts per entry (kernels only; device functions are counted into nothing)."""
    module = parse_file(path)
    rows = {}
    for f in module.entries():
        row = dict.fromkeys(COLUMNS, 0)
        for s in f.instrs():
            for k in kind(s.op):
                row[k] += 1
        rows[f.name] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suites", nargs="*", help="suite names (default: all)")
    parser.add_argument("--entries", action="store_true", help="one row per kernel entry")
    parser.add_argument("--json", help="also write the counts to this file")
    args = parser.parse_args()

    table = {}
    for path in sorted((ROOT / "corpus" / "out").glob("*/*.ptx")):
        if args.suites and path.parent.name not in args.suites:
            continue
        table[str(path.relative_to(ROOT / "corpus" / "out"))] = count(path)

    print(f"{'file / entry':60s}" + "".join(f"{c:>9s}" for c in COLUMNS))
    for name, entries in table.items():
        total = {c: sum(e[c] for e in entries.values()) for c in COLUMNS}
        print(f"{name + f' ({len(entries)} entries)':60s}" + "".join(f"{total[c]:9d}" for c in COLUMNS))
        if args.entries:
            for entry, row in entries.items():
                short = entry if len(entry) <= 56 else entry[:26] + "…" + entry[-29:]
                print(f"  {short:58s}" + "".join(f"{row[c]:9d}" for c in COLUMNS))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
