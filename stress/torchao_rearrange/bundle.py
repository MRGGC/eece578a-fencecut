#!/usr/bin/env python3
"""Assemble the Runpod bundle of the torchao #4278 GPU test:
build/stress/torchao_rearrange/bundle/ = runner.py, cudrv.py, cubin/<arm>.cubin, manifest.json,
sass_check.json. Refuses unless the cubins are the ones build.py recorded and the SASS check (run
here, on those exact cubins) passes. Writes build/stress/torchao_rearrange/bundle.sha256 (sha256sum
format, one line per bundle file, plus the digest of that list).

    python3 stress/torchao_rearrange/bundle.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build" / "stress" / "torchao_rearrange"
OUT = BUILD / "bundle"
ARMS = ("stripped", "before", "after", "control")


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((BUILD / "manifest.json").read_text())
    rc = subprocess.run([sys.executable, str(HERE / "sass_check.py")], stdout=subprocess.DEVNULL).returncode
    check = json.loads((BUILD / "sass_check.json").read_text())
    if rc != 0 or not check["pass"]:
        sys.exit("refused: the SASS check failed (see build/stress/torchao_rearrange/sass_check.json)")
    for kn, o in manifest["after_vs_real_after"].items():
        if not o["fence_ordinals_equal"]:
            print(f"note: {kn}: after-arm fence ordinals differ from the real after build: {o}")
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "cubin").mkdir(parents=True)
    for arm in ARMS:
        cubin = BUILD / "cubin" / f"{arm}.cubin"
        key = str(cubin.relative_to(ROOT))
        digest = sha(cubin)
        if manifest["files"][key] != digest or check["cubins"][arm] != digest:
            sys.exit(f"refused: {key} is not the cubin build.py recorded and sass_check.py checked")
        shutil.copy2(cubin, OUT / "cubin" / cubin.name)
    for f in ("runner.py", "cudrv.py"):
        shutil.copy2(HERE / f, OUT / f)
    for f in ("manifest.json", "sass_check.json"):
        shutil.copy2(BUILD / f, OUT / f)
    for cache in list(OUT.rglob("__pycache__")):
        shutil.rmtree(cache)
    assert not any("__pycache__" in p.parts for p in OUT.rglob("*")), "__pycache__ in the bundle"
    lines = [f"{sha(p)}  {p.relative_to(OUT)}" for p in sorted(OUT.rglob("*")) if p.is_file()]
    listing = "\n".join(lines) + "\n"
    total = hashlib.sha256(listing.encode()).hexdigest()
    (BUILD / "bundle.sha256").write_text(listing + f"# sha256 of the lines above: {total}\n")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(listing + f"bundle digest (sha256 of the list): {total}")
    print(f"bundle {OUT.relative_to(ROOT)}: {size} bytes; SASS check passed on the shipped cubins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
