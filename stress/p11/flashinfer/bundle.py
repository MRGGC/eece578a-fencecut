#!/usr/bin/env python3
"""Assemble the C4 Runpod bundle: build/stress/p11/flashinfer/bundle/ =
    run.py, manifest.json, sass_check.json, bin/<version>/msa_stress (before, main, patched), bundle.sha256.

    scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python stress/p11/flashinfer/bundle.py

Refuses (exit 1) unless:
  * sass_check.py, re-run here, passes (none has the window, patched differs from main only by the
    fence pairs, pos lacks / pos_fixed has #6138's pinned fences), on the cubins build.sh extracted;
  * each executable embeds exactly that cubin (cuobjdump -xelf of the executable; the FlashInfer TU's
    sm_100a cubin must be byte-identical to bin/<version>/msa.cubin);
  * the sources are the ones prep_src.py recorded (src/SOURCES.json; patch sha256 included).
Then writes manifest.json (arms, shapes, profiles, limits, sha256 of everything) and bundle.sha256.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build" / "stress" / "p11" / "flashinfer"
OUT = BUILD / "bundle"
FILE = "csrc/msa_decode_nvfp4_specialized.cu"

ARMS = {
    "pos": {"binary": "before", "role": "pos", "what": "pinned family at #6138's parent f77a20b (no proxy fence)"},
    "pos_fixed": {"binary": "main", "role": "pos_fixed", "what": "pinned family at main 5013c18 == the fix 84eb132"},
    "none": {"binary": "main", "role": "none", "what": "general family at main 5013c18, as shipped (no proxy fence)"},
    "patched": {"binary": "patched", "role": "patched",
                "what": "general family at main + results/candidate-patches/flashinfer_general.diff"},
}
# Every shape: seq 8192 per request, 64 query heads / 4 KV heads unless set (t64/t128: 32/2), head_dim 128, page 128, causal,
# seqlen_q 1, num_pages = batch * 64 (upstream _page_count). Routing (STATIC.md): family and split
# are what the real host entry chooses; the exe asserts them on the recorded launch.
SHAPES = {
    "b33": {"batch": 33, "topk": 16, "max_blocks": 128, "family": "pinned", "split": 1, "seed": 1033,
            "arms": ["pos", "pos_fixed"], "why": "#6138 dose row (upstream B200 0/3000)"},
    "b64": {"batch": 64, "topk": 16, "max_blocks": 128, "family": "pinned", "split": 1, "seed": 42,
            "arms": ["pos", "pos_fixed"], "why": "#6138 row (B200 3/3000); seed 42 = the test's b64 row (40 + index 2)"},
    "b128": {"batch": 128, "topk": 16, "max_blocks": 128, "family": "pinned", "split": 1, "seed": 1128,
             "arms": ["pos", "pos_fixed"], "why": "#6138 row (B200 19/3000)"},
    "b32": {"batch": 32, "topk": 16, "max_blocks": 128, "family": "general", "split": 2, "seed": 40,
            "arms": ["none", "patched"], "why": "upstream general row (clustered split 2); seed 40 = the test's b32 row"},
    "b16": {"batch": 16, "topk": 16, "max_blocks": 128, "family": "general", "split": 4, "seed": 1016,
            "arms": ["none", "patched"], "why": "upstream general row (clustered split 4)"},
    "g64": {"batch": 64, "topk": 16, "max_blocks": 64, "family": "general", "split": 1, "seed": 2064,
            "arms": ["none", "patched"],
            "why": "general split 1, never measured upstream: max_blocks 64 (= ceil(8192/128), an upstream-tested width) leaves the pinned envelope"},
    "g128": {"batch": 128, "topk": 16, "max_blocks": 64, "family": "general", "split": 1, "seed": 2128,
             "arms": ["none", "patched"], "why": "as g64, two waves of CTAs on 148 SMs"},
    # tp 2 serving geometry (32 query / 2 KV heads; upstream test file tests/msa_ops/test_msa_nvfp4_decode_sm100.py:27-31
    # calls the general family "the tp 2 (32/2) and tp 4 (16/1) SERVING path"). Added 2026-12-06 before the prereg
    # freeze (advisor item 8). max_blocks stays at upstream's 128; the head counts leave the pinned envelope.
    "t128": {"batch": 128, "topk": 16, "max_blocks": 128, "family": "general", "split": 1, "seed": 3128,
             "qo_heads": 32, "kv_heads": 2, "arms": ["none", "patched"],
             "why": "tp 2 serving geometry, tiles 256 > 128 -> general split 1 (unclustered; never measured upstream)"},
    "t64": {"batch": 64, "topk": 16, "max_blocks": 128, "family": "general", "split": 2, "seed": 3064,
            "qo_heads": 32, "kv_heads": 2, "arms": ["none", "patched"],
            "why": "tp 2 serving geometry, tiles 128 -> general split 2 (clustered)"},
}
for s in SHAPES.values():
    s.setdefault("seq", 8192)
    s.setdefault("qo_heads", 64)
    s.setdefault("kv_heads", 4)
# A priori time per call (us) for sizing before the smoke phase has measured it (README: estimate).
US_GUESS = {"b33": 45, "b64": 50, "b128": 100, "b32": 30, "b16": 25, "g64": 60, "g128": 110,
            "t128": 60, "t64": 35}
PROFILES = {
    "smoke": {"calls": 200},
    "pilot": {"budget_s": 75, "rounds": 2, "calls": {"pinned": 20000, "general": 20000}},
    "main": {"budget_s": 300, "rounds": 4, "calls": {"pinned": 50000, "general": 300000}},
}
LIMITS = {"grace_s": 20, "smoke_component_s": 12, "process_overhead_s": 0.5, "budget_fill": 0.9,
          "min_calls_per_process": 1000, "wall_factor": 2.5, "wall_extra_s": 15, "inject_per_process": 2,
          "captures_per_process": 8}


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def embedded_cubins(exe: pathlib.Path) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([str(ROOT / "scripts" / "capped.sh"), "-m", "2G", "cuobjdump", "-xelf", "all", str(exe)],
                       cwd=d, check=True, capture_output=True)
        return [sha(p) for p in sorted(pathlib.Path(d).glob("*.cubin"))]


def main() -> int:
    r = subprocess.run([sys.executable, str(HERE / "sass_check.py")], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print("REFUSED: the SASS check failed", file=sys.stderr)
        return 1
    check = json.loads((BUILD / "sass_check.json").read_text())
    sources = json.loads((BUILD / "src" / "SOURCES.json").read_text())
    patch = ROOT / "results" / "candidate-patches" / "flashinfer_general.diff"
    if sources["patched"]["patch_sha256"] != sha(patch):
        print("REFUSED: the patch changed since prep_src.py", file=sys.stderr)
        return 1
    binaries = {}
    for v in ("before", "main", "patched"):
        b = BUILD / "bin" / v
        src = BUILD / "src" / v / FILE
        if sha(src) != sources[v]["sha256"]:
            print(f"REFUSED: src/{v} differs from SOURCES.json", file=sys.stderr)
            return 1
        cub = sha(b / "msa.cubin")
        if cub != check["cubins"][v]:
            print(f"REFUSED: {v}'s cubin is not the one the SASS check ran on", file=sys.stderr)
            return 1
        if cub not in embedded_cubins(b / "msa_stress"):
            print(f"REFUSED: {v}'s executable does not embed the checked cubin", file=sys.stderr)
            return 1
        binaries[v] = {"path": f"bin/{v}/msa_stress", "sha256": sha(b / "msa_stress"), "cubin_sha256": cub,
                       "source_sha256": sources[v]["sha256"], "build": json.loads((b / "build.json").read_text())}
    if OUT.exists():
        shutil.rmtree(OUT)
    for v in binaries:
        (OUT / "bin" / v).mkdir(parents=True)
        shutil.copy2(BUILD / "bin" / v / "msa_stress", OUT / "bin" / v / "msa_stress")
    shutil.copy2(HERE / "run.py", OUT / "run.py")
    shutil.copy2(BUILD / "sass_check.json", OUT / "sass_check.json")
    manifest = {
        "bundle": "p11-flashinfer (C4)", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": sources, "patch": {"path": str(patch.relative_to(ROOT)), "sha256": sha(patch)},
        "binaries": binaries, "arms": ARMS, "shapes": SHAPES,
        "pairs": [["pos", "pos_fixed"], ["none", "patched"]],
        "profiles": PROFILES, "limits": LIMITS, "us_per_call_guess": US_GUESS,
        "sass_check": {"file": "sass_check.json", "sha256": sha(OUT / "sass_check.json"), "pass": check["pass"]},
        "oracle": "per call: output prefilled with the sentinel 0xFFFF (bf16) -> entry -> device hash per CTA "
                  "output block (one (q row, kv head), 4 KiB) against the reference call's; whole-output hash "
                  "histogram; any non-modal hash is a disagreement; differing blocks captured (bounded); "
                  "injected control = one bit flipped in one block, must be caught exactly; golden = the "
                  "reference output against an fp32 host reference on 8 sampled blocks (cosine >= 0.99, "
                  "rel_fro <= 0.06, upstream _assert_peer)",
        "recommended_timeout_s": {p: PROFILES[p]["budget_s"] + 20 + 60 for p in ("pilot", "main")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    lines = [f"{sha(p)}  {p.relative_to(OUT)}" for p in sorted(OUT.rglob("*")) if p.is_file()]
    (OUT / "bundle.sha256").write_text("\n".join(lines) + "\n")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"bundle {OUT.relative_to(ROOT)}: {size} bytes, {len(lines)} files; bundle.sha256 {sha(OUT / 'bundle.sha256')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
