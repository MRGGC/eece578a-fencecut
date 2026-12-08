#!/usr/bin/env python3
"""Assemble the Runpod bundle: build/stress/tilelang_fa/bundle/ = runner.py, cudrv.py, the cubins,
manifest.json and sass_check.json. Refuses unless the cubins are the ones build.py recorded and the
SASS check (run here on those exact cubins) shows the window in `none` and the fence chain in
`fenced` for both K and V.

    python3 stress/tilelang_fa/bundle.py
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
BUILD = ROOT / "build" / "stress" / "tilelang_fa"
OUT = BUILD / "bundle"


def main() -> int:
    manifest = json.loads((BUILD / "manifest.json").read_text())
    subprocess.run([sys.executable, str(HERE / "sass_check.py")], check=True, stdout=subprocess.DEVNULL)
    check = json.loads((BUILD / "sass_check.json").read_text())
    for name, sites in check["windows"].items():
        for site, w in sites.items():
            buf = w["summary"][site]
            if name.endswith(".none"):
                assert buf["pending"] > 0 and w["fence_chain"] is None, (name, site, buf)
            else:
                assert buf["pending"] == 0 and buf["no-sb"] == 0 and w["fence_chain"]["fence_waits_membar"] \
                    and w["fence_chain"]["arrive_waits_fence"], (name, site, w["fence_chain"])
    (OUT / "cubin").mkdir(parents=True, exist_ok=True)
    for cubin in sorted((BUILD / "cubin").glob("*.cubin")):
        key = str(cubin.relative_to(ROOT))
        digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
        assert manifest["files"][key] == digest, key
        assert check["cubins"].get(cubin.stem, digest) == digest, cubin.stem
        shutil.copy2(cubin, OUT / "cubin" / cubin.name)
    for f in ("runner.py", "cudrv.py"):
        shutil.copy2(HERE / f, OUT / f)
    for f in ("manifest.json", "sass_check.json"):
        shutil.copy2(BUILD / f, OUT / f)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"bundle {OUT.relative_to(ROOT)}: {size} bytes; SASS check passed on the shipped cubins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
