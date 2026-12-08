#!/usr/bin/env python3
"""Prepare the three source trees the C4 harness builds (third_party/ is never modified):

    build/stress/p11/flashinfer/src/before/csrc/msa_decode_nvfp4_specialized.cu   f77a20b  (arm pos)
    build/stress/p11/flashinfer/src/main/csrc/...                                5013c18 == 84eb132
                                                                                  (arms pos_fixed, none)
    build/stress/p11/flashinfer/src/patched/csrc/...   main + results/candidate-patches/flashinfer_general.diff

main is taken from third_party/bugs/b2_flashinfer_6138/after/ after checking that its sha256 equals
the copy of main fetched on 2026-12-06 (build/stress/p11/flashinfer/upstream/main_5013c18/, if present).
Writes src/SOURCES.json (sha256 of each file and of the patch).

    python3 stress/p11/flashinfer/prep_src.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TP = ROOT / "third_party" / "bugs" / "b2_flashinfer_6138"
OUT = ROOT / "build" / "stress" / "p11" / "flashinfer" / "src"
PATCH = ROOT / "results" / "candidate-patches" / "flashinfer_general.diff"
FILE = "csrc/msa_decode_nvfp4_specialized.cu"
MAIN_SHA = "5013c1838edb77ab845811e76de91d5b63fe9d37"
FIX_SHA = "84eb132c81cddec73cf1d5343bd2a1424bc08af8"
PARENT_SHA = "f77a20b2afb9664b5d2be3b452ee460fa61e2f64"
MAIN_FILE_SHA256 = "d8d6822bbcf82570710a47a69cc26efa2478c55bb09a273e34c6a531f8065820"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    after = TP / "after" / FILE
    if sha(after) != MAIN_FILE_SHA256:
        sys.exit(f"{after} is not main {MAIN_SHA[:7]}'s file")
    fetched = ROOT / "build/stress/p11/flashinfer/upstream/main_5013c18" / FILE
    if fetched.exists() and sha(fetched) != MAIN_FILE_SHA256:
        sys.exit("the fetched main differs from third_party after/")
    for name, src in (("before", TP / "before" / FILE), ("main", after), ("patched", after)):
        dst = OUT / name / FILE
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    subprocess.run(["patch", "-s", "-p1", "-i", str(PATCH)], cwd=OUT / "patched", check=True)
    rec = {
        "before": {"sha": PARENT_SHA, "sha256": sha(OUT / "before" / FILE)},
        "main": {"sha": MAIN_SHA, "same_file_as": FIX_SHA, "sha256": sha(OUT / "main" / FILE)},
        "patched": {"base": MAIN_SHA, "patch": str(PATCH.relative_to(ROOT)), "patch_sha256": sha(PATCH),
                    "sha256": sha(OUT / "patched" / FILE)},
    }
    (OUT / "SOURCES.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
