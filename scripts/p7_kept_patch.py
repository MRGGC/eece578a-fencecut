#!/usr/bin/env python3
"""Save, for each 'reused' P7 map (our GEMM driver built with -DFENCECUT_PROF), the patch that turns
the corpus PTX into nvcc's kept PTX the map was taken from -> results/p7-kept/<kept sha256>.json.
dyncost.check_map rebuilds the kept PTX from it when build/ is gone.

    .venv/bin/python scripts/p7_kept_patch.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.dyncost import apply_kept_patch, kept_patch  # noqa: E402

out = ROOT / "results/p7-kept"
out.mkdir(parents=True, exist_ok=True)
for m in sorted(ROOT.glob("results/p7-profiles/*/*/MAP.json")):
    raw = json.loads(m.read_text())
    if raw.get("declared") != "reused":
        continue
    suite, name = m.parent.parent.name, m.parent.name
    base_name = name if (ROOT / "corpus/out" / suite / f"{name}.ptx").is_file() else name.rsplit(".", 1)[0]
    base = (ROOT / "corpus/out" / suite / f"{base_name}.ptx").read_bytes()
    kept = (ROOT / raw["file"]).read_bytes()
    patch = kept_patch(base, kept)
    assert patch["sha256"] == raw["sha256"], m
    assert apply_kept_patch(base, patch) == kept, m
    (out / f"{raw['sha256']}.json").write_text(json.dumps(patch, indent=0) + "\n")
    print(f"{m.relative_to(ROOT)}: {len(patch['ops'])} op(s), {sum(len(o[2]) for o in patch['ops'])} line(s)")
