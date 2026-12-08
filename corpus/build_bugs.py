#!/usr/bin/env python3
"""Build the P8 bug corpus: every bug's before and after versions to PTX (`personal/p8-plan.md`).

    python3 corpus/build_bugs.py list                   # the bug table
    python3 corpus/build_bugs.py records                # check every record (corpus/bugs/_schema.py)
    python3 corpus/build_bugs.py fetch [ID ...]         # sources into third_party/bugs/<id>/<version>/
    python3 corpus/build_bugs.py build [ID ...] [--version V] [--arch A] [--force] [--probe]
    python3 corpus/build_bugs.py gate [ID ...]          # pair gates -> corpus/out/bugs/<id>/gates.json

One module per bug, corpus/bugs/<id>.py (the record BUG plus fetch() and build(); the interface is
in corpus/bugs/_schema.py). Outputs: corpus/out/bugs/<id>/<version>.<arch>.ptx and, next to it,
<version>.<arch>.json (the version's own repo, sha, patch and its sha256, compiler, command).

Same-path staging (plan D6): each version is copied to build/bugs/stage/<id>/ (patches applied
there) and compiled from that path, so before and after have the same `.loc` paths.

Pre-registration (plan D2): a held-out bug is built only once results/p8-prereg.md is frozen (it
contains a line starting with '**Status: FROZEN**'). Compiler bugs may be built with --probe before
that (output in build/bugs/probe/, never in corpus/out/): finding a kernel that triggers a
compiler pass needs a compile. Development bugs (already measured in P3) build at any time.

Laptop memory (CLAUDE.md): every compile goes through heavy(), which takes one of the two
machine-wide scripts/heavy.sh slots and runs the command under scripts/capped.sh (6G default).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.bugs._schema import Bug, Version, check_bug  # noqa: E402

BUGS_DIR = ROOT / "corpus" / "bugs"
PATCHES = BUGS_DIR / "patches"
THIRD = ROOT / "third_party" / "bugs"
STAGE = ROOT / "build" / "bugs" / "stage"
PROBE = ROOT / "build" / "bugs" / "probe"
OUT = ROOT / "corpus" / "out" / "bugs"
PREREG = ROOT / "results" / "p8-prereg.md"
HEAVY = ROOT / "scripts" / "heavy.sh"
CAPPED = ROOT / "scripts" / "capped.sh"
UA = "fencecut-corpus"          # generic client name for GitHub downloads


# ------------------------------------------------------------------------------------- loading

def load_bugs(ids: list[str] | None = None) -> dict[str, object]:
    """{id: module} for corpus/bugs/<id>.py (files starting with '_' are not bugs)."""
    mods = {}
    for path in sorted(BUGS_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        if ids and path.stem not in ids:
            continue
        spec = importlib.util.spec_from_file_location(f"p8bug_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        bug = getattr(mod, "BUG", None)
        if not isinstance(bug, Bug):
            raise SystemExit(f"{path}: no BUG record")
        if bug.id != path.stem:
            raise SystemExit(f"{path}: BUG.id {bug.id!r} != module name")
        mods[path.stem] = mod
    missing = set(ids or []) - set(mods)
    if missing:
        raise SystemExit(f"unknown bug(s): {sorted(missing)}")
    return mods


def version(bug: Bug, name: str) -> Version:
    return next(v for v in bug.versions if v.name == name)


def root_version(bug: Bug, v: Version) -> Version:
    """The upstream version a 'patch' / 'compiler' version is built from."""
    while v.kind != "upstream":
        v = version(bug, v.base)
    return v


def patch_chain(bug: Bug, v: Version) -> list[pathlib.Path]:
    """The patches to apply, base first."""
    chain = []
    while v.kind != "upstream":
        if v.kind == "patch":
            chain.append(PATCHES / v.patch)
        v = version(bug, v.base)
    return chain[::-1]


# ------------------------------------------------------------------------------------- helpers

def heavy(cmd: list[str], *, mem: str = "6G", cwd: pathlib.Path | None = None,
          env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """Run one heavy command (nvcc, ptxas, a TileLang/Triton compile) in a heavy.sh slot under a
    capped.sh memory cap. Never raise `mem` above 9G, and only with nothing else heavy running."""
    res = subprocess.run([str(HEAVY), str(CAPPED), "-m", mem, *cmd], cwd=cwd, env=env,
                         capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({res.returncode}):\n{res.stderr[-3000:]}")
    return res


def fetch_subset(repo: str, sha: str, paths: list[str], dest: pathlib.Path) -> None:
    """The listed paths (files or directories, repo-relative) of repo@sha into dest, from the
    codeload tarball (one download, only those members extracted)."""
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://codeload.github.com/{repo}/tar.gz/{sha}"
    members = [f"*/{p}" for p in paths]
    curl = subprocess.Popen(["curl", "-sfL", "-A", UA, url], stdout=subprocess.PIPE)
    tar = subprocess.run(["tar", "-xz", "-C", str(dest), "--strip-components=1", "--wildcards", *members],
                         stdin=curl.stdout, capture_output=True, text=True)
    curl.stdout.close()
    if curl.wait() != 0 or tar.returncode != 0:
        raise RuntimeError(f"fetch {repo}@{sha[:10]} {paths} failed: {tar.stderr[-500:]}")


def fetch_file(repo: str, sha: str, path: str, dest: pathlib.Path) -> None:
    """One file of repo@sha into dest/path (raw.githubusercontent.com)."""
    out = dest / path
    out.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["curl", "-sfL", "-A", UA, "-o", str(out),
                          f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"])
    if res.returncode != 0:
        raise RuntimeError(f"fetch {repo}@{sha[:10]}:{path} failed")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prereg_frozen() -> bool:
    return PREREG.exists() and any(l.startswith("**Status: FROZEN**") for l in PREREG.read_text().splitlines())


def nvcc_version() -> str:
    res = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
    return res.stdout.strip().splitlines()[-1] if res.returncode == 0 else ""


# ------------------------------------------------------------------------------------- commands

def cmd_list(mods) -> int:
    print(f"{'id':32} {'tier':4} {'split':8} {'kind':8} {'status':13} versions")
    for bid, mod in mods.items():
        b = mod.BUG
        vs = ", ".join(f"{v.name}:{v.fix_status}" for v in b.versions)
        print(f"{bid:32} {b.tier:4} {b.split:8} {b.kind:8} {b.status:13} {vs}")
    return 0


def cmd_records(mods) -> int:
    bad = 0
    for bid, mod in mods.items():
        problems = check_bug(mod.BUG)
        for v in mod.BUG.versions:
            if v.kind == "patch" and not (PATCHES / v.patch).exists():
                problems.append(f"{v.name}: patch file {v.patch} not found")
        if problems:
            bad += 1
            print(f"{bid}: " + "; ".join(problems))
    print(f"{len(mods)} record(s), {bad} with problems")
    return 1 if bad else 0


def source_dir(bug: Bug, v: Version) -> pathlib.Path:
    return THIRD / bug.id / root_version(bug, v).name


def cmd_fetch(mods) -> int:
    for bid, mod in mods.items():
        bug = mod.BUG
        if not hasattr(mod, "fetch"):
            print(f"{bid}: no fetch() (not built)")
            continue
        for v in bug.versions:
            if v.kind != "upstream":
                continue
            d = source_dir(bug, v)
            stamp = d / "SOURCE"
            if stamp.exists() and v.sha in stamp.read_text():
                continue
            tmp = pathlib.Path(tempfile.mkdtemp(prefix=".fetch.", dir=THIRD.parent if THIRD.parent.exists() else None))
            try:
                mod.fetch(v, tmp)
                (tmp / "SOURCE").write_text(f"github.com/{v.repo} {v.sha}\n")
                if d.exists():
                    shutil.rmtree(d)
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), str(d))
                print(f"{bid}/{v.name}: {v.repo}@{v.sha[:10]}")
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)
    return 0


def stage(bug: Bug, v: Version) -> pathlib.Path:
    """Copy the version's source tree to build/bugs/stage/<id>/ and apply its patches there."""
    src = source_dir(bug, v)
    if not src.exists():
        raise SystemExit(f"{bug.id}/{v.name}: sources missing; run `build_bugs.py fetch {bug.id}`")
    dst = STAGE / bug.id
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)
    for p in patch_chain(bug, v):
        res = subprocess.run(["patch", "-p1", "--forward", "--batch", "-i", str(p)], cwd=dst,
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"{bug.id}/{v.name}: patch {p.name} does not apply:\n{res.stdout[-1500:]}")
    return dst


def cmd_build(mods, args) -> int:
    frozen = prereg_frozen()
    for bid, mod in mods.items():
        bug = mod.BUG
        if not hasattr(mod, "build"):
            print(f"{bid}: no build() (status {bug.status})")
            continue
        if args.probe and bug.kind != "compiler":
            raise SystemExit(f"{bid}: --probe is only for compiler bugs")
        if bug.split == "held-out" and not args.probe and not frozen:
            raise SystemExit(f"{bid}: held-out bug; results/p8-prereg.md is not frozen yet (plan D2)")
        for v in bug.versions:
            if args.version and v.name != args.version:
                continue
            for arch in bug.archs:
                if args.arch and arch != args.arch:
                    continue
                base = (PROBE if args.probe else OUT) / bid
                out = base / f"{v.name}.{arch}.ptx"
                meta_path = out.with_suffix(".json")
                if out.exists() and meta_path.exists() and not args.force:
                    continue
                base.mkdir(parents=True, exist_ok=True)
                st = stage(bug, v)
                cmd = mod.build(v, arch, st, out)
                if not out.exists():
                    raise SystemExit(f"{bid}/{v.name}/{arch}: build() wrote no {out}")
                text = out.read_text()
                meta = {
                    "bug": bid, "version": v.name, "arch": arch, "kind": v.kind,
                    "fix_status": v.fix_status, "repo": root_version(bug, v).repo,
                    "sha": root_version(bug, v).sha, "base": v.base, "patch": v.patch,
                    "patch_sha256": [sha256(p) for p in patch_chain(bug, v)],
                    "compiler": v.compiler, "cmd": cmd, "stage": str(st.relative_to(ROOT)),
                    "ptx_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "lines": text.count("\n"),
                    "entries": sum(1 for l in text.splitlines() if ".entry" in l and not l.lstrip().startswith("//")),
                    "nvcc": nvcc_version(), "probe": bool(args.probe),
                    "built": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                meta_path.write_text(json.dumps(meta, indent=1) + "\n")
                print(f"{bid}/{v.name}/{arch}: {meta['lines']} lines, {meta['entries']} entries")
    return 0


def cmd_gate(mods) -> int:
    """Pair gates per bug and arch (plan Part 3): every version assembles with ptxas; the site's
    opcodes occur in every version; the commands are equal across kernel-bug versions; and, from
    fencecut.fixdiff.pair_gates, the strip-equal check (ordinal identity or predicate) and that the
    site's lines appear in some `.loc` frame."""
    from fencecut.ptx import parse_file
    try:
        from fencecut import fixdiff
    except ImportError:
        fixdiff = None
    rc = 0
    for bid, mod in mods.items():
        bug = mod.BUG
        report = {}
        for arch in bug.archs:
            files = {v.name: OUT / bid / f"{v.name}.{arch}.ptx" for v in bug.versions}
            if not all(f.exists() for f in files.values()):
                report[arch] = {"ok": False, "problems": ["not every version is built"]}
                continue
            problems = []
            metas = {n: json.loads(f.with_suffix(".json").read_text()) for n, f in files.items()}
            if bug.kind == "kernel" and len({json.dumps(m["cmd"]) for m in metas.values()}) != 1:
                problems.append("versions were built with different commands")
            asm = {}
            for n, f in files.items():
                # relocatable PTX (-rdc=true, e.g. DeepEP with extern NVSHMEM symbols) assembles
                # only as a compile-only object: ptxas -c
                rdc = any(str(w).startswith("-rdc=true") or str(w) == "-rdc" for w in metas[n]["cmd"])
                r = heavy(["ptxas", f"-arch={arch}", *(["-c"] if rdc else []), "-o", os.devnull, str(f)],
                          check=False)
                asm[n] = r.returncode == 0
                if not asm[n]:
                    problems.append(f"{n}: ptxas failed: {r.stderr[-300:]}")
            ops_seen = {}
            for n, f in files.items():
                mod_ptx = parse_file(str(f))
                ops = {s.op for fn in mod_ptx.functions for s in fn.stmts if s.kind == "instr"}
                for site in bug.sites:
                    for part in ("source", "sink", "release"):
                        m = getattr(site, part).get(n)
                        if m and m.ops and not any(o.startswith(p) for o in ops for p in m.ops):
                            problems.append(f"{n}: site {site.name}: no {part} opcode {m.ops}")
                ops_seen[n] = len(ops)
            pair = fixdiff.pair_gates(bug, files) if fixdiff and hasattr(fixdiff, "pair_gates") else "pending"
            if isinstance(pair, dict):
                problems += pair.get("problems", [])
            report[arch] = {"ok": not problems, "problems": problems, "assembles": asm, "pair": pair}
            rc |= bool(problems)
        (OUT / bid).mkdir(parents=True, exist_ok=True)
        (OUT / bid / "gates.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"{bid}: " + ", ".join(f"{a} {'ok' if r['ok'] else 'FAIL'}" for a, r in report.items()))
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "records", "fetch", "build", "gate"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--version")
    ap.add_argument("--arch")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)
    mods = load_bugs(args.ids or None)
    if args.command == "list":
        return cmd_list(mods)
    if args.command == "records":
        return cmd_records(mods)
    if args.command == "fetch":
        return cmd_fetch(mods)
    if args.command == "build":
        return cmd_build(mods, args)
    return cmd_gate(mods)


if __name__ == "__main__":
    sys.exit(main())
