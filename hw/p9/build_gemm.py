#!/usr/bin/env python3
"""Build the P9 GEMM timers (hw/p9/README.md section 4): build/p9/bin/gemm_time_<config>.

    .venv/bin/python -m hw.p9.build_gemm [CONFIG ...] [--gate-only] [--cap 6g]

For each config (default: all five, ONE AT A TIME), in the CUDA 13.5 container
(nvidia/cuda:13.5.0-devel-ubuntu24.04, as hw/ptxswap builds the P6 binaries; the laptop's glibc is
too new for the worker):

    nvcc <the corpus flags of the config> -cudart static -o build/p9/bin/gemm_time_<config> \
         hw/p9/gemm_time.cu -lcuda

The corpus flags are hw/ptxswap's (corpus/out/cutlass/meta.json via hw.ptxswap.kernels.Kernel: -arch,
-O3, -std=c++17, -lineinfo, --expt-relaxed-constexpr, -DNDEBUG, the CUTLASS -I paths, -DGEMM_SM90 /
-DGEMM_SM100, -DSCHEDULE_PINGPONG, -DCLUSTER_M); static cudart as hw/ptxswap; -lcuda for the driver
API (the worker provides libcuda.so.1). Every container run holds a scripts/heavy.sh slot and runs
with --memory=CAP --memory-swap=CAP (hw.ptxswap.kit.container); the logs go to
build/p9/bin/logs/<config>/.

Gate (per config): the SASS of every function embedded in the timer (`cuobjdump -sass`, through
scripts/heavy.sh scripts/capped.sh) equals the SASS embedded in the P6 original binary of that
config (build/hw/<config>/original/<config>), function by function, so `native` is the shipped
kernel. The GEMM entry (_ZN7cutlass13device_kernel...) is recorded for the job's harness_args.entry.
ABI gate (no GPU): `gemm_time_<config> --describe` gives sizeof(Params) and the block; the shipped
cubin's ELF (`cuobjdump -elf` of build/hw/<config>/original/keep/*.cubin) must give the entry exactly
one parameter of that size, and max threads equal to the block (the runtime asserts the size again
on every loaded cubin with cuFuncGetParamInfo).

Writes build/p9/bin/build.json (merged per config): binary sha256 and size, the nvcc command, the
build record, the gate, the sha256 of the sources (corpus/src/cutlass_gemm.cu must not change).
Exit 1 if a build or a gate fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shlex
import subprocess
import sys
import time

from hw.ptxswap import core, kit
from hw.ptxswap.kernels import F, Kernel

CONFIGS = ("coop_c1", "coop_c2", "pingpong_c1", "sm100_1sm_c1", "sm100_2sm_c2")
SRC = F / "hw/p9/gemm_time.cu"
HEADER = F / "hw/p9/p9_rounds.cuh"
DRIVER = F / "corpus/src/cutlass_gemm.cu"
OUT = F / "build/p9/bin"
ENTRY_PREFIX = "_ZN7cutlass13device_kernel"


def log(msg: str) -> None:
    print(f"[p9.build_gemm] {msg}", file=sys.stderr, flush=True)


def binary(config: str) -> pathlib.Path:
    return OUT / f"gemm_time_{config}"


def nvcc_cmd(config: str) -> list[str]:
    k = Kernel(config)
    return ["nvcc", *k.flags, "-cudart", "static", "-o", str(binary(config)), str(SRC), "-lcuda"]


# ---------------------------------------------------------------------------------- SASS

FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SECTION_END = re.compile(r"^\s*(Fatbin |code for |\.{3,}|=+$)")


def sass_functions(text: str) -> dict[str, list[str]]:
    """{function: [SASS lines, stripped]} of `cuobjdump -sass` output. A function's lines run from its
    `Function :` header to the next header or the next fatbin/code section header."""
    out: dict[str, list[str]] = {}
    cur: list[str] | None = None
    for line in text.splitlines():
        m = FUNC.match(line)
        if m:
            name = m.group(1)
            if name in out:
                raise ValueError(f"function {name} appears twice in the SASS")
            cur = out[name] = []
            continue
        if SECTION_END.match(line):
            cur = None
            continue
        if cur is not None and line.strip():
            cur.append(line.strip())
    return out


def cuobjdump_sass(path: pathlib.Path) -> str:
    r = subprocess.run([str(kit.HEAVY), str(kit.CAPPED), "-m", "6G", "cuobjdump", "-sass", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cuobjdump -sass {path}: rc {r.returncode}: {r.stderr[-2000:]}")
    return r.stdout


def sass_digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def compare_sass(ours: dict[str, list[str]], ref: dict[str, list[str]]) -> dict:
    """The gate: same function set and, per function, the same SASS lines."""
    entries = sorted(f for f in ours if f.startswith(ENTRY_PREFIX))
    differing = sorted(f for f in set(ours) & set(ref) if ours[f] != ref[f])
    only_ours, only_ref = sorted(set(ours) - set(ref)), sorted(set(ref) - set(ours))
    entry = entries[0] if len(entries) == 1 else None
    return {
        "entry": entry,
        "entries_found": entries,
        "functions": {"ours": len(ours), "p6_original": len(ref)},
        "only_ours": only_ours[:10], "only_p6_original": only_ref[:10], "differing": differing[:10],
        "entry_sass_equal": entry is not None and ours.get(entry) == ref.get(entry),
        "entry_sass_lines": len(ours.get(entry, [])) if entry else 0,
        "entry_sass_sha256": sass_digest(ours[entry]) if entry else None,
        "native_sass_equals_p6_original": entry is not None and not differing and not only_ours and not only_ref,
    }


def gate(config: str) -> dict:
    ref_bin = Kernel(config).binary("original")
    if not ref_bin.exists():
        return {"native_sass_equals_p6_original": False, "error": f"no P6 original binary {ref_bin}"}
    ours = sass_functions(cuobjdump_sass(binary(config)))
    ref = sass_functions(cuobjdump_sass(ref_bin))
    g = compare_sass(ours, ref)
    g.update(p6_original=str(ref_bin.relative_to(F)), p6_original_sha256=core.sha256(ref_bin))
    return g


# ---------------------------------------------------------------------------------- ABI

INFO_SECTION = re.compile(r"^\.nv\.info\.(\S+)\s*$")
KPARAM = re.compile(r"Index\s*:\s*(0x[0-9a-f]+)\s+Ordinal\s*:\s*(0x[0-9a-f]+)\s+Offset\s*:\s*(0x[0-9a-f]+)\s+"
                    r"Size\s*:\s*(0x[0-9a-f]+)")


def elf_kernel_info(text: str) -> dict[str, dict]:
    """{function: {"params": [(ordinal, size)], "max_threads": [x, y, z] | None}} from `cuobjdump -elf`
    (the .nv.info.<function> sections: EIATTR_KPARAM_INFO, EIATTR_MAX_THREADS)."""
    out: dict[str, dict] = {}
    cur = None
    attr = None
    for line in text.splitlines():
        m = INFO_SECTION.match(line)
        if m:
            cur = out.setdefault(m.group(1), {"params": [], "max_threads": None})
            attr = None
            continue
        if cur is None:
            continue
        if line.startswith(".") or (line and not line[0].isspace()):
            cur = None
            continue
        if "Attribute:" in line:
            attr = line.split("Attribute:", 1)[1].strip()
        elif "Value:" in line and attr == "EIATTR_KPARAM_INFO":
            k = KPARAM.search(line)
            if k:
                cur["params"].append((int(k.group(2), 16), int(k.group(4), 16)))
        elif "Value:" in line and attr == "EIATTR_MAX_THREADS":
            cur["max_threads"] = [int(x, 16) for x in line.split("Value:", 1)[1].split()]
    for f in out.values():
        f["params"].sort()
    return out


def describe(config: str) -> dict:
    """The timer's compile-time facts (`--describe`: no CUDA call, no GPU)."""
    r = subprocess.run([str(binary(config)), "--describe"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"{binary(config)} --describe: rc {r.returncode}: {r.stderr[-500:]}")
    return json.loads(r.stdout)


def abi_gate(config: str, entry: str | None) -> dict:
    """sizeof(Params) of the timer equals the entry's one parameter in the shipped (P6 original)
    cubin, and the timer's block equals the cubin's max threads (when the cubin records them)."""
    d = describe(config)
    cubin = Kernel(config).cubin("original")
    r = subprocess.run([str(kit.HEAVY), str(kit.CAPPED), "-m", "6G", "cuobjdump", "-elf", str(cubin)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cuobjdump -elf {cubin}: rc {r.returncode}: {r.stderr[-1000:]}")
    info = elf_kernel_info(r.stdout).get(entry or "", {"params": [], "max_threads": None})
    params = info["params"]
    block = d["block"]
    mt = info["max_threads"]
    return {"describe": d, "cubin": str(cubin.relative_to(F)), "cubin_params": params, "cubin_max_threads": mt,
            "params_match": len(params) == 1 and params[0][1] == d["params_bytes"],
            "block_match": mt is None or mt == block,
            "ok": len(params) == 1 and params[0][1] == d["params_bytes"] and (mt is None or mt == block)}


# ---------------------------------------------------------------------------------- build

def sources() -> dict[str, str]:
    return {str(p.relative_to(F)): core.sha256(p) for p in (SRC, HEADER, DRIVER)}


def build(config: str, cap: str) -> dict:
    logs = OUT / "logs" / config
    logs.mkdir(parents=True, exist_ok=True)
    for f in ("build.json", "build.log"):
        (logs / f).unlink(missing_ok=True)
    binary(config).unlink(missing_ok=True)
    cmd = nvcc_cmd(config)
    (logs / "cmd.txt").write_text(shlex.join(cmd) + "\n")
    return kit.container(logs, '"$@"', cmd, cap)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", help=f"default: all of {CONFIGS}")
    ap.add_argument("--gate-only", action="store_true", help="re-run the SASS gate on the existing binaries")
    ap.add_argument("--cap", default="6g")
    args = ap.parse_args(argv)
    configs = args.configs or list(CONFIGS)
    for c in configs:
        if c not in CONFIGS:
            sys.exit(f"unknown config {c}; known: {', '.join(CONFIGS)}")
    kit.cap_ok(args.cap, solo=False)
    OUT.mkdir(parents=True, exist_ok=True)
    bj = OUT / "build.json"
    out = json.loads(bj.read_text()) if bj.exists() else {"schema": "p9-gemm-build/1", "configs": {}}
    driver_before = core.sha256(DRIVER)
    rc = 0
    for c in configs:     # one at a time: each build holds one heavy slot and a 6 GB container
        t0 = time.time()
        row = out["configs"].get(c, {}) if args.gate_only else {}
        if not args.gate_only:
            row["build"] = build(c, args.cap)
            row["nvcc_cmd"] = nvcc_cmd(c)
            row["corpus_flags"] = list(Kernel(c).flags)
            row["image"] = kit.IMAGE
        ok_build = binary(c).exists() and (args.gate_only or row["build"].get("rc") == 0)
        row.update(config=c, arch=Kernel(c).arch, binary=str(binary(c).relative_to(F)))
        if ok_build:
            row.update(sha256=core.sha256(binary(c)), bytes=binary(c).stat().st_size)
            row["gate"] = gate(c)
            row["abi"] = abi_gate(c, row["gate"].get("entry"))
        else:
            row["gate"] = {"native_sass_equals_p6_original": False, "error": "no binary"}
            row["abi"] = {"ok": False, "error": "no binary"}
        row["sources"] = sources()
        row["ok"] = bool(ok_build and row["gate"].get("native_sass_equals_p6_original") and row["abi"].get("ok"))
        row["seconds"] = round(time.time() - t0, 1)
        out["configs"][c] = row
        bj.write_text(json.dumps(out, indent=1) + "\n")
        log(f"{c}: ok={row['ok']} entry_sass_equal={row['gate'].get('entry_sass_equal')} "
            f"abi={row['abi'].get('ok')} bytes={row.get('bytes')} {row['seconds']} s")
        rc |= not row["ok"]
    driver_after = core.sha256(DRIVER)
    out["driver_sha256"] = {"before": driver_before, "after": driver_after, "unchanged": driver_before == driver_after}
    bj.write_text(json.dumps(out, indent=1) + "\n")
    if driver_before != driver_after:
        log("corpus/src/cutlass_gemm.cu changed during the build")
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
