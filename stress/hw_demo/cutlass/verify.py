#!/usr/bin/env python3
"""Check the PTX-swap builds of stress/hw_demo/cutlass/build.sh and assemble the Runpod bundle.

    python3 stress/hw_demo/cutlass/verify.py     # -> build/jobs/hw_demo/cutlass/{gemm_*,run.py,manifest.json}

Checks (all recorded in manifest.json; light work: cuobjdump on three small binaries):
  * PTX identity: the PTX nvcc keeps in the container vs corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx;
  * A/A: the identity swap (aa) gives original's binary byte for byte; a plain nvcc build (no --keep)
    embeds original's cubin; the corpus-PTX swap gives original's SASS;
  * SASS: FENCE.VIEW.ASYNC per kernel and per variant vs the P4 record in results/place.jsonl
    (operation optimize, checks.sass.fence_view_async = [in, out] of the GEMM kernel).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import re
import shutil
import struct
import subprocess

F = pathlib.Path(__file__).resolve().parents[3]
B = F / "build/hw_demo/cutlass"
JOB = F / "build/jobs/hw_demo/cutlass"
CORPUS_PTX = F / "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx"
CUBIN = "cutlass_gemm.compute_90a.sm_90a.cubin"
KPTX = "cutlass_gemm.compute_90a.ptx"
SHIP = ["original", "relaxed", "defensive"]
P4_FILE = "gemm_sm90_coop_c1.sm_90a.ptx"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def binary(v: str) -> pathlib.Path:
    return B / v / f"gemm_{v}"


def sass(path: pathlib.Path) -> str:
    return subprocess.run(["cuobjdump", "-sass", str(path)], capture_output=True, text=True, check=True).stdout


def fences(text: str) -> dict:
    """FENCE.VIEW.ASYNC addresses and instruction counts per kernel (gemm / reference)."""
    out: dict = {}
    kern = None
    for line in text.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            kern = "gemm" if "device_kernel" in m.group(1) else "reference"
            out.setdefault(kern, {"fence_view_async": [], "insns": 0, "insns_non_nop": 0})
            continue
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*)", line)
        if kern and m:
            out[kern]["insns"] += 1
            out[kern]["insns_non_nop"] += " NOP" not in m.group(2) and not m.group(2).startswith("NOP")
            if "FENCE.VIEW.ASYNC" in m.group(2):
                out[kern]["fence_view_async"].append("0x" + m.group(1).lstrip("0"))
    for k in out.values():
        k["fence_count"] = len(k["fence_view_async"])
    return out


def elf_sections(p: pathlib.Path) -> dict:
    """name -> sha256 of an ELF64 file's sections (enough to say which sections two cubins differ in)."""
    d = p.read_bytes()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    stroff, strsize = hdrs[shstrndx][4], hdrs[shstrndx][5]
    names = d[stroff:stroff + strsize]
    out = {}
    for h in hdrs:
        name = names[h[0]:names.index(b"\0", h[0])].decode()
        body = b"" if h[1] == 8 else d[h[4]:h[4] + h[5]]   # SHT_NOBITS
        out[name or "<null>"] = hashlib.sha256(body).hexdigest()[:16]
    return out


def ptx_diff(a: pathlib.Path, b: pathlib.Path) -> dict:
    la, lb = a.read_text().splitlines(), b.read_text().splitlines()
    d = [l for l in difflib.unified_diff(la, lb, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    return {"identical": a.read_bytes() == b.read_bytes(), "changed_lines": len(d), "diff": d[:40]}


def p4_records() -> dict:
    recs = {}
    for line in (F / "results/place.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("file", "").endswith(P4_FILE) and r.get("operation") == "optimize" and \
                "device_kernel" in r.get("entry", ""):   # the GEMM kernel row, not reference_gemm
            recs[r["mode"]] = {k: r.get(k) for k in ("added", "kept", "removed", "cost", "shipped")} | {
                "fence_view_async": r["checks"]["sass"]["fence_view_async"],
                "fence_addrs": [c["fence"] for c in r["checks"]["sass"].get("chains", [])]}
    return recs


def main() -> None:
    m: dict = {"what": "fencecut hardware smoke test: CUTLASS Hopper GEMM (corpus/src/cutlass_gemm.cu -DGEMM_SM90 "
                       "-DCLUSTER_M=1, Cooperative, TMA-store epilogue, cluster 1x1), one host program, three sm_90a "
                       "device-code variants by PTX swap",
               "run": "python3 cutlass/run.py --out out   # from the bundle's parent dir; writes out/cutlass.json",
               "build": {}, "checks": {}, "variants": {}}
    for v in ["original", "plain", "aa", "corpus", "relaxed", "defensive"]:
        d = B / v
        e = {"cmd": (d / "cmd.txt").read_text().strip(), "build": json.loads((d / "build.json").read_text())}
        if (d / "replay.sh").exists():
            e["replay_steps"] = [l for l in (d / "replay.sh").read_text().splitlines()
                                 if l and not l.startswith(("set ", "export "))]
            e["swap"] = json.loads((d / "swap.json").read_text())
        m["build"][v] = e

    # PTX identity
    kept = B / "original/keep" / KPTX
    m["checks"]["ptx_identity"] = ptx_diff(kept, CORPUS_PTX) | {
        "kept": str(kept), "corpus": str(CORPUS_PTX),
        "explanation": "the container's CUDA is /usr/local/cuda, the corpus build's /opt/cuda (same nvcc 13.5.37): "
                       "only the .file paths of 3 CUDA headers differ, which feed only line info"}
    for v, p in [("relaxed", "relaxed"), ("defensive", "defensive")]:
        src = F / f"results/place-demo/gemm_sm90_coop_c1.optimize.{p}.ptx"
        m["checks"][f"ptx_{v}_vs_corpus"] = ptx_diff(CORPUS_PTX, src) | {"ptx": str(src)}

    # SASS + A/A
    texts = {v: sass(binary(v)) for v in ["original", "plain", "aa", "corpus", "relaxed", "defensive"]}
    orig_cubin = (B / "original/keep" / CUBIN).read_bytes()
    m["checks"]["aa"] = {
        "aa_binary_equals_original": sha(binary("aa")) == sha(binary("original")),
        "aa_cubin_equals_original": sha(B / "aa/keep" / CUBIN) == sha(B / "original/keep" / CUBIN),
        "plain_binary_embeds_original_cubin": orig_cubin in binary("plain").read_bytes(),
        "plain_sass_equals_original": texts["plain"] == texts["original"],
        "plain_binary_equals_original": sha(binary("plain")) == sha(binary("original")),
        "plain_binary_note": "host side differs only because -o differs (gemm_plain vs gemm_original names the "
                             "dlink files); the embedded cubin is the same",
        "corpus_sass_equals_original": texts["corpus"] == texts["original"],
        "corpus_cubin_sections_differing_from_original": sorted(
            k for k, h in elf_sections(B / "corpus/keep" / CUBIN).items()
            if elf_sections(B / "original/keep" / CUBIN).get(k) != h),
    }
    p4 = p4_records()
    m["checks"]["p4_records"] = p4
    base = fences(texts["original"])
    for v in SHIP + ["corpus", "aa", "plain"]:
        fv = fences(texts[v])
        e = {"binary_sha256": sha(binary(v)),
             "sass": fv}
        if (B / v / "keep" / CUBIN).exists():
            e["cubin_sha256"] = sha(B / v / "keep" / CUBIN)
            e["ptx_sha256"] = sha(B / v / "keep" / KPTX)
            e["binary_embeds_cubin"] = (B / v / "keep" / CUBIN).read_bytes() in binary(v).read_bytes()
        if v in p4:
            want = p4[v]["fence_view_async"]
            got = [base["gemm"]["fence_count"], fv["gemm"]["fence_count"]]
            # P4's chains name the SASS address of every fence fencecut placed (moved or added)
            e["p4"] = {"fence_view_async_record": want, "fence_view_async_here": got, "match": want == got,
                       "fence_addrs_here": fv["gemm"]["fence_view_async"],
                       "p4_placed_fence_addrs": p4[v]["fence_addrs"],
                       "addrs_match": set(p4[v]["fence_addrs"]) <= set(fv["gemm"]["fence_view_async"])}
        m["variants"][v] = e

    # bundle
    if JOB.exists():
        shutil.rmtree(JOB)
    JOB.mkdir(parents=True)
    for v in SHIP:
        shutil.copy2(binary(v), JOB / f"gemm_{v}")
    shutil.copy2(F / "stress/hw_demo/cutlass/run.py", JOB / "run.py")
    m["variants"] = {k: m["variants"][k] for k in SHIP} | {k: m["variants"][k] for k in m["variants"] if k not in SHIP}
    m["bundle_files"] = {p.name: sha(p) for p in sorted(JOB.iterdir())}
    (JOB / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    size = sum(p.stat().st_size for p in JOB.iterdir())

    c = m["checks"]
    print(json.dumps({
        "ptx_identity": {k: c["ptx_identity"][k] for k in ("identical", "changed_lines")},
        "relaxed_vs_corpus_lines": c["ptx_relaxed_vs_corpus"]["changed_lines"],
        "defensive_vs_corpus_lines": c["ptx_defensive_vs_corpus"]["changed_lines"],
        "aa": c["aa"],
        "fences": {v: {"gemm": m["variants"][v]["sass"]["gemm"]["fence_count"],
                       "ref": m["variants"][v]["sass"]["reference"]["fence_count"],
                       "p4": m["variants"][v].get("p4", {}).get("fence_view_async_record"),
                       "match": m["variants"][v].get("p4", {}).get("match"),
                       "addrs_match": m["variants"][v].get("p4", {}).get("addrs_match")} for v in SHIP},
        "sha256": {v: m["variants"][v]["binary_sha256"] for v in SHIP},
        "bundle": str(JOB), "bundle_bytes": size}, indent=1))


if __name__ == "__main__":
    main()
