#!/usr/bin/env python3
"""Assemble the P6 job bundle of one GPU from its parts (light; no GPU, no submission).

    python3 hw/assemble_bundle.py --gpu h100     # -> build/jobs/p6_h100/
    python3 hw/assemble_bundle.py --gpu b200     # -> build/jobs/p6_b200/
    python3 hw/assemble_bundle.py --gpu h100 --parts cutlass_h100_followup --name p6_h100_followup \
        --note 'P6 follow-up'                    # -> build/jobs/p6_h100_followup/ (explicit parts)

--parts names the part dirs of build/jobs/p6_parts/ to collect (default: every *_<gpu> dir), --name
the bundle (default p6_<gpu>; its manifest is build/jobs/<name>.manifest.json). A named bundle may not
be one of the frozen P6 bundles.

Collects every part dir build/jobs/p6_parts/*_<gpu>/ (copied under its directory name). The part contract (CUTLASS parts:
hw/ptxswap/part.py; TileLang parts follow the same):
  part.json  {"name", "gpu", "timeout_s", "files": {relpath: sha256}}; every file the part needs is listed
  run.py     stdlib; run as `python3 run.py --out OUT` with cwd = the part dir and OUT absolute; writes
             OUT/<name>.json = {"ok": bool, "cases": [...], "gpu_uuid": ...}; exits 0 even when a case
             fails, nonzero only on a harness error
The assembler checks every sha256, copies the listed files to build/jobs/p6_<gpu>/<name>/, writes
parts.json and run_all.py (hw/ptxswap/run_all.py: runs each part in a subprocess with its timeout,
checks the sha256s again on the worker, writes run_all.json and env.json with the GPU UUID), and
refuses if
  * the summed part timeouts exceed 450 s (the job timeout is that sum + 30 s, at most 480 s), or
  * the request would exceed Runpod's /run payload limit (10 MB: the bundle is sent base64-encoded
    inside the JSON body by runpod/client.py; tar.gz exactly as client.py's pack()).
It prints the bundle size, the client command for the coordinator and the worst-case cost.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pathlib
import shlex
import shutil
import sys
import tarfile

F = pathlib.Path(__file__).resolve().parents[1]
PARTS = F / "build/jobs/p6_parts"
MAX_PART_TIMEOUTS_S = 450
JOB_OVERHEAD_S = 30            # env.json, unpacking, sha256 checks
MAX_JOB_TIMEOUT_S = 480
PAYLOAD_LIMIT = 10 * 1000 * 1000   # Runpod /run body limit (10 MB); counted on the base64 text
ENVELOPE = 2048                    # the JSON around bundle_b64 (cmd, mode, timeout, policy)
COLD_START_S = {"h100": 60, "b200": 60}   # client.py budgets 60 s; B200 cold starts were about 45 s
FROZEN_BUNDLES = ("p6_h100", "p6_b200", "p6_h100_ex88")   # bundles of P6 jobs that ran


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack(bundle: pathlib.Path) -> bytes:
    """runpod/client.py's pack(), byte for byte (tar.gz level 9, fixed owners and times)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for path in sorted(bundle.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                info = tar.gettarinfo(path, str(path.relative_to(bundle)))
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with path.open("rb") as f:
                    tar.addfile(info, f)
    return buf.getvalue()


def check_part(d: pathlib.Path, gpu: str) -> tuple[dict, list[str]]:
    problems = []
    try:
        part = json.loads((d / "part.json").read_text())
    except Exception as e:  # noqa: BLE001
        return {}, [f"{d.name}: part.json unreadable: {e!r}"]
    for key in ("name", "gpu", "timeout_s", "files"):
        if key not in part:
            problems.append(f"{d.name}: part.json has no {key!r}")
    if problems:
        return part, problems
    if part["gpu"] != gpu:
        problems.append(f"{d.name}: gpu {part['gpu']!r}, not {gpu!r}")
    if "run.py" not in part["files"]:
        problems.append(f"{d.name}: run.py is not listed in part.json files")
    for rel, h in part["files"].items():
        p = d / rel
        if not p.is_file():
            problems.append(f"{d.name}/{rel}: missing")
        elif sha256(p) != h:
            problems.append(f"{d.name}/{rel}: sha256 differs from part.json")
    return part, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, choices=("h100", "b200"))
    ap.add_argument("--skip", nargs="*", default=[], help="part names to leave out")
    ap.add_argument("--parts", nargs="+", help="part dirs of build/jobs/p6_parts/ (default: every *_<gpu>)")
    ap.add_argument("--name", help="bundle name (default p6_<gpu>)")
    ap.add_argument("--note", help="the client command's --note (default: P6 production kernels (<parts>))")
    args = ap.parse_args(argv)
    bundle = args.name or f"p6_{args.gpu}"
    if args.name and bundle in FROZEN_BUNDLES:
        sys.exit(f"refused: {bundle} is a frozen P6 bundle; give a new --name")
    if args.parts:
        missing = [p for p in args.parts if not (PARTS / p).is_dir()]
        if missing:
            sys.exit(f"refused: no part dir {', '.join(missing)} in {PARTS}")
        dirs = [PARTS / p for p in args.parts if p not in args.skip]
    else:
        dirs = sorted(d for d in PARTS.glob(f"*_{args.gpu}") if d.is_dir() and d.name not in args.skip)
    if not dirs:
        sys.exit(f"no parts in {PARTS}/*_{args.gpu}")
    parts, problems = [], []
    for d in dirs:
        part, bad = check_part(d, args.gpu)
        problems += bad
        parts.append((d, part))
    names = [p.get("name") for _, p in parts]
    for n in set(names):
        if names.count(n) > 1:
            problems.append(f"two parts write {n}.json (part.json name {n!r})")
    if problems:
        sys.exit("refused:\n  " + "\n  ".join(problems))
    total = sum(p["timeout_s"] for _, p in parts)
    if total > MAX_PART_TIMEOUTS_S:
        sys.exit(f"refused: the part timeouts sum to {total} s > {MAX_PART_TIMEOUTS_S} s: "
                 + ", ".join(f"{p['name']} {p['timeout_s']}" for _, p in parts))

    dest = F / f"build/jobs/{bundle}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for d, part in parts:
        to = dest / d.name
        to.mkdir()
        shutil.copy2(d / "part.json", to / "part.json")
        for rel, h in part["files"].items():
            (to / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(d / rel, to / rel)
            if sha256(to / rel) != h:
                sys.exit(f"refused: {part['name']}/{rel} changed while copying")
    shutil.copy2(F / "hw/ptxswap/run_all.py", dest / "run_all.py")
    bundle_meta = {"bundle": bundle, "gpu": args.gpu, "parts": [d.name for d, _ in parts],
                   "results": {d.name: f"out/{p['name']}.json" for d, p in parts},
                   "timeouts_s": {d.name: p["timeout_s"] for d, p in parts}}
    (dest / "parts.json").write_text(json.dumps(bundle_meta, indent=1) + "\n")

    packed = pack(dest)
    b64 = len(base64.b64encode(packed))
    if b64 + ENVELOPE > PAYLOAD_LIMIT:
        sys.exit(f"refused: the request would be {b64 + ENVELOPE} bytes > {PAYLOAD_LIMIT} "
                 f"(tar.gz {len(packed)} bytes); split the bundle or drop a part")
    job_timeout = min(total + JOB_OVERHEAD_S, MAX_JOB_TIMEOUT_S)
    ep = json.loads((F / "runpod/endpoints.json").read_text())[args.gpu]
    worst = (job_timeout + COLD_START_S[args.gpu] + 5) * ep["usd_per_s"]
    # client.py's own worst case (its check_budget) uses timeout + 60 s cold start + 5 s idle
    manifest = {"gpu": args.gpu, "parts": bundle_meta["parts"], "part_timeouts_s": bundle_meta["timeouts_s"],
                "job_timeout_s": job_timeout, "tar_gz_bytes": len(packed), "request_bytes_est": b64 + ENVELOPE,
                "payload_limit_bytes": PAYLOAD_LIMIT, "worst_case_usd": round(worst, 3),
                "files": {str(p.relative_to(dest)): sha256(p) for p in sorted(dest.rglob("*")) if p.is_file()}}
    (F / f"build/jobs/{bundle}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    note = args.note or f"P6 production kernels ({', '.join(bundle_meta['parts'])})"
    cmd = (f"python3 runpod/client.py run --gpu {args.gpu} --bundle build/jobs/{bundle} "
           f"--timeout {job_timeout} --max-wait 900 --note {shlex.quote(note)} "
           f"-- python3 run_all.py --out out")
    print(json.dumps({k: manifest[k] for k in manifest if k != "files"}, indent=1))
    print(f"bundle: {dest.relative_to(F)}  ({len(packed) / 1e6:.2f} MB tar.gz, {(b64 + ENVELOPE) / 1e6:.2f} MB request "
          f"of {PAYLOAD_LIMIT / 1e6:.0f} MB)")
    print(f"worst case: ${worst:.2f} ({job_timeout} s + {COLD_START_S[args.gpu]} s cold start + 5 s idle at "
          f"${ep['usd_per_s']}/s)")
    print(f"client command (coordinator, from {F}):\n  {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
