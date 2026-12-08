#!/usr/bin/env python3
"""Gate for the host-only change to corpus/src/cutlass_gemm.cu (P6): the device PTX of all five
GEMM configs must stay byte-identical to corpus/out/cutlass/*.ptx.

    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python hw/ptxswap/gemm_ptx_gate.py [--out DIR]
    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python hw/ptxswap/gemm_ptx_gate.py --prof [--out DIR]

Each config is rebuilt with the exact command recorded in corpus/out/cutlass/meta.json, with only
`-o` pointed at build/p6/ptx_gate/ (or --out; the P6 follow-up uses build/p6_followup/ptx_gate so that
the first gate's record stays), and corpus/out and meta.json are not touched, one at a time, each nvcc
in a 6G memory-capped scope (scripts/capped.sh). Writes <out>/gate.json; exit 1 if any PTX differs.

--prof (P7): the same commands plus -DFENCECUT_PROF (default out build/p7/ptx_gate_prof). Each PTX
must equal the corpus PTX except for exactly one added line, the counter array's declaration
`.global .align 8 .b8 __fencecut_prof[32768];` (core.prof_decl_identity; here, built with the corpus's
own toolchain, the rest must be byte-identical).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

F = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F))
from hw.ptxswap import core  # noqa: E402

CONFIGS = ["gemm_sm90_coop_c1.sm_90a.ptx", "gemm_sm90_coop_c2.sm_90a.ptx", "gemm_sm90_pingpong_c1.sm_90a.ptx",
           "gemm_sm100_1sm_c1.sm_100a.ptx", "gemm_sm100_2sm_c2.sm_100a.ptx"]
OUT = F / "build/p6/ptx_gate"
OUT_PROF = F / "build/p7/ptx_gate_prof"
PROF_DEFINE = "-DFENCECUT_PROF"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gate_cmd(cmd: list[str], out: pathlib.Path, prof: bool) -> list[str]:
    """The corpus command with -o OUT (and -DFENCECUT_PROF before the source with --prof)."""
    cmd = list(cmd)
    cmd[cmd.index("-o") + 1] = str(out)
    if prof:
        cmd.insert(len(cmd) - 1, PROF_DEFINE)
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, help=f"output dir (default {OUT.relative_to(F)}, "
                                                     f"with --prof {OUT_PROF.relative_to(F)})")
    ap.add_argument("--prof", action="store_true", help="build with -DFENCECUT_PROF: one declaration line may differ")
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    args = ap.parse_args(argv)
    out_dir = args.out or (OUT_PROF if args.prof else OUT)
    out_dir = out_dir if out_dir.is_absolute() else F / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((F / "corpus/out/cutlass/meta.json").read_text())["files"]
    src = F / "corpus/src/cutlass_gemm.cu"
    rows, ok = {}, True
    for name in args.configs:
        out = out_dir / name
        cmd = gate_cmd(meta[name]["cmd"], out, args.prof)
        t0 = time.time()
        r = subprocess.run([str(F / "scripts/capped.sh"), "-m", "6G", *cmd], capture_output=True, text=True)
        corpus = F / "corpus/out/cutlass" / name
        row = {"rc": r.returncode, "seconds": round(time.time() - t0, 1), "sha256_rebuilt": sha(out) if out.exists() else None,
               "sha256_corpus": sha(corpus), "stderr": r.stderr[-1500:], "cmd": cmd}
        if args.prof:
            pid = core.prof_decl_identity(out.read_text(), corpus.read_text()) if r.returncode == 0 else {}
            same = r.returncode == 0 and pid.get("decl_lines") == 1 and pid.get("identical") is True
            row["prof_decl"] = {k: pid.get(k) for k in ("decl_lines", "decl_line", "identical", "changed_lines",
                                                         "only_file_lines", "only_debug_info", "accepted", "diff")}
            row["one_declaration_only"] = same
        else:
            same = r.returncode == 0 and out.read_bytes() == corpus.read_bytes()
            row["identical"] = same
        ok &= same
        rows[name] = row
        print(f"{name}: rc {r.returncode}, {'one declaration only' if args.prof else 'identical'} {same}, "
              f"{row['seconds']} s", flush=True)
    key = "all_one_declaration_only" if args.prof else "all_identical"
    (out_dir / "gate.json").write_text(json.dumps({"source_sha256": sha(src), "prof": args.prof, key: ok,
                                                   "configs": rows}, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
