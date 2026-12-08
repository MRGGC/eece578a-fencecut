#!/usr/bin/env python3
"""run.py of a P7 follow-up GEMM part (results/p7-prereg.md, Deviation 5). Stdlib only.

    python3 run.py --out OUT [--dry]

The part ships the P6/P7 GEMM worker unchanged as worker.py (hw/ptxswap/worker.py, byte for byte)
and profjson.py (hw/p7/profjson.py). This file only sets profjson.ROOT to plan.json's
"profile_root" (here "p7-fu"), so that the worker writes its profiles to
OUT/p7-fu/<suite>/<name_arch>/<gpu>.<shape>.json instead of OUT/p7-profiles/..., and then runs
worker.py as __main__ with the same arguments. Everything else (sha256 checks, the order of runs,
gates, OUT/<name>.json) is the worker's.
"""
from __future__ import annotations

import json
import pathlib
import re
import runpy
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    plan = json.loads((HERE / "plan.json").read_text())
    root = plan.get("profile_root", "p7-profiles")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", root):
        raise SystemExit(f"bad profile_root {root!r}")
    sys.path.insert(0, str(HERE))
    import profjson                     # the worker imports the same module object later
    profjson.ROOT = root
    runpy.run_path(str(HERE / "worker.py"), run_name="__main__")


if __name__ == "__main__":
    main()
