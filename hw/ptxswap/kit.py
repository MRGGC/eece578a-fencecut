#!/usr/bin/env python3
"""PTX-swap kit (P6): build one host program per kernel and rebuild it with other device PTX.

Generalized from stress/hw_demo/cutlass/{build.sh, replay.py, verify.py} (coop_c1, sm_90a only).
Run from the repo root (F):

    .venv/bin/python -m hw.ptxswap.kit original KERNEL [--cap 6g]
        nvcc --keep build in the CUDA 13.5 container, preceded by `nvcc -dryrun > dryrun.txt`
        -> build/hw/KERNEL/original/{KERNEL, keep/, dryrun.txt, cmd.txt, build.json}
    .venv/bin/python -m hw.ptxswap.kit ptxcheck KERNEL
        kept PTX vs corpus/out/cutlass/<file>: only `.file` lines may differ -> ptx_identity.json
    .venv/bin/python -m hw.ptxswap.kit swap KERNEL [VARIANT ...]
        for each variant (default: aa + every variant in build/p6/KERNEL/variants.json): copy the
        original's intermediates, put the variant PTX in place, replay the dryrun from ptxas on
        -> build/hw/KERNEL/VARIANT/{KERNEL, keep/, replay.sh, swap.json, build.json}
    .venv/bin/python -m hw.ptxswap.kit verify KERNEL
        A/A gate, per-function SASS fence counts and addresses against each variant's placement log,
        sasspos check of repair variants, sha256s -> build/hw/KERNEL/verify.json (exit 1 on a failed gate)
    .venv/bin/python -m hw.ptxswap.kit command KERNEL [--cap 12g]
        print the container command of `original` without running it (ex88 is staged this way)

`original` and `command` take --define NAME (repeatable): -DNAME is added to the build. P7's
profiling builds use `--tag p7prof --define FENCECUT_PROF` (hw/p7/gemm.py drives them).

Every subcommand takes --tag T: the build set build/hw_T/KERNEL and its variants build/p6_T/KERNEL
(the P6 follow-up, scripts/p6_followup.py, uses --tag followup; the frozen P6 builds stay untouched).

Every container run holds a scripts/heavy.sh slot (HEAVY_LOCK_DIR) and runs with
`docker --memory=CAP --memory-swap=CAP` (default 6g, no swap); a run waits until `free -m` shows
8000 MB available. A cap above 6g is refused unless --solo is given (CLAUDE.md: the coordinator
runs ex88 alone under 12g).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

from . import core
from .kernels import F, Kernel

IMAGE = "nvidia/cuda:13.5.0-devel-ubuntu24.04"
HEAVY = F / "scripts/heavy.sh"
CAPPED = F / "scripts/capped.sh"


def log(msg: str) -> None:
    print(f"[kit] {msg}", file=sys.stderr, flush=True)


def wait_mem(need_mb: int = 8000) -> None:
    while True:
        avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
        if avail >= need_mb:
            return
        log(f"available memory {avail} MB < {need_mb} MB, waiting")
        time.sleep(30)


def cap_ok(cap: str, solo: bool) -> None:
    gb = float(cap.lower().rstrip("g"))
    if gb > 6 and not solo:
        sys.exit(f"refused: cap {cap} > 6g needs --solo (both heavy slots free, run alone)")


def docker_argv(script: str, args: list[str], cap: str) -> list[str]:
    """`docker run` of `bash -c script args...` in the 13.5 container, the repo mounted at its own
    path (so -I paths and PTX .file names match the corpus build), as the calling user."""
    return ["docker", "run", "--rm", f"--memory={cap}", f"--memory-swap={cap}", "--userns=host",
            "--entrypoint=", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{F}:{F}", "-w", str(F),
            IMAGE, "bash", "-c", script, "_", *args]


# the container side: run the build, then record rc, seconds and the cgroup's memory.peak
WRAP = r'''
out=$1; shift; script=$1; shift
t0=$(date +%s.%N)
bash -c "$script" _ "$@" > "$out/build.log" 2>&1; rc=$?
t1=$(date +%s.%N)
peak=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo null)
printf '{"rc": %d, "seconds": %.1f, "memory_peak_bytes": %s, "nvcc": "%s"}\n' \
  $rc $(awk "BEGIN{print $t1-$t0}") $peak "$(nvcc --version | tail -1)" > "$out/build.json"
exit $rc
'''


def container(out: pathlib.Path, script: str, args: list[str], cap: str, heavy: bool = True) -> dict:
    gb = float(cap.lower().rstrip("g"))
    wait_mem(8000 if gb <= 6 else 16000)     # a solo run above 6g (ex88: 12g) waits for 16 GB available
    argv = docker_argv(WRAP, [str(out), script, *args], cap)
    if heavy:
        argv = [str(HEAVY), *argv]
    t0 = time.time()
    r = subprocess.run(argv)
    info = json.loads((out / "build.json").read_text()) if (out / "build.json").exists() else {"rc": r.returncode}
    info.update(cap=cap, image=IMAGE, wall_s=round(time.time() - t0, 1))
    (out / "build.json").write_text(json.dumps(info) + "\n")
    log(f"{out.relative_to(F)}: {info}")
    return info


# ---------------------------------------------------------------------------------- original

def original_cmd(k: Kernel, defines: list[str] | None = None) -> list[str]:
    """The nvcc --keep build of the original; `defines` (e.g. FENCECUT_PROF, P7) are added as -D flags."""
    d = k.dir("original")
    flags = list(k.flags) + [f"-D{x}" for x in defines or []]
    return core.build_cmd(flags, k.source, str(k.binary("original")), str(d / "keep"))


ORIGINAL_SCRIPT = '"$@" -dryrun > "$DRY" 2>&1 && "$@"'


def cmd_original(args) -> int:
    k = Kernel(args.kernel, args.tag)
    cap_ok(args.cap, args.solo)
    d = k.dir("original")
    if d.exists():
        shutil.rmtree(d)
    (d / "keep").mkdir(parents=True)
    cmd = original_cmd(k, args.define)
    (d / "cmd.txt").write_text(shlex.join(cmd) + "\n")
    script = f'DRY={shlex.quote(str(d / "dryrun.txt"))}; ' + ORIGINAL_SCRIPT
    info = container(d, script, cmd, args.cap)
    return 0 if info.get("rc") == 0 else 1


def cmd_command(args) -> int:
    """Print what `original` would run (ex88: the coordinator runs it solo under 12g)."""
    k = Kernel(args.kernel, args.tag)
    d = k.dir("original")
    cmd = original_cmd(k, args.define)
    script = f'DRY={shlex.quote(str(d / "dryrun.txt"))}; ' + ORIGINAL_SCRIPT
    argv = [f"HEAVY_LOCK_DIR={os.environ.get('HEAVY_LOCK_DIR', '<lock dir>')}", str(HEAVY),
            *docker_argv(WRAP, [str(d), script, *cmd], args.cap)]
    print(f"rm -rf {shlex.quote(str(d))} && mkdir -p {shlex.quote(str(d / 'keep'))} && "
          f"echo {shlex.quote(shlex.join(cmd))} > {shlex.quote(str(d / 'cmd.txt'))} && \\\n  " + shlex.join(argv))
    print(f"# then: .venv/bin/python -m hw.ptxswap.kit ptxcheck {k.name}")
    return 0


# ---------------------------------------------------------------------------------- ptxcheck

def cmd_ptxcheck(args) -> int:
    k = Kernel(args.kernel, args.tag)
    res = core.ptx_identity(k.kept_ptx().read_text(), k.corpus_ptx.read_text())
    res.update(kept=str(k.kept_ptx()), corpus=str(k.corpus_ptx),
               kept_sha256=core.sha256(k.kept_ptx()), corpus_sha256=core.sha256(k.corpus_ptx))
    (k.build / "ptx_identity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({x: res[x] for x in ("identical", "changed_lines", "only_file_lines", "only_debug_info",
                                          "loc_lines_differing")}))
    return 0 if core.ptx_accepted(res) else 1


# ---------------------------------------------------------------------------------- swap

def variants_of(k: Kernel) -> dict[str, pathlib.Path]:
    """name -> PTX of every variant: aa (the kept PTX itself), corpus (the corpus PTX: its SASS must
    equal the original's, which shows the kept and corpus PTX differ in debug info only) and
    build/p6/<k>/variants.json's."""
    out = {"aa": k.kept_ptx(), "corpus": k.corpus_ptx, "base": k.kept_ptx()}
    vj = k.p6 / "variants.json"
    if vj.exists():
        for v in json.loads(vj.read_text())["variants"]:
            out[v["name"]] = F / v["ptx"]
    return out


# replayed exactly as nvcc ran (the A/A and the corpus SASS gates); every other variant, and `base`
# (the kept PTX, shipped as the original), is replayed with core.ship_steps' packaging
VERBATIM = ("aa", "corpus")


def cmd_swap(args) -> int:
    k = Kernel(args.kernel, args.tag)
    cap_ok(args.cap, args.solo)
    known = variants_of(k)
    names = args.variants or list(known)
    lines = core.dryrun_lines((k.dir("original") / "dryrun.txt").read_text())
    rc = 0
    for v in names:
        if v == "original":
            sys.exit("'original' is built by `kit original`")
        ptx = known.get(v) if v in known else None
        if ptx is None:
            sys.exit(f"unknown variant {v}; known: {', '.join(known)}")
        d = k.dir(v)
        ptx_bytes = ptx.read_bytes()      # read first: aa's PTX lives in original's keep dir
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        mine = core.retarget(lines, str(k.dir("original")), str(d))
        exports, steps = core.replay_steps(mine, k.arch, str(k.keep(v)), k.ptx_name)
        ship = v not in VERBATIM
        if ship:      # the shipped binaries: same cubin, fatbin without the arch PTX, uncompressed
            steps = core.ship_steps(steps, k.arch, pathlib.Path(k.source).stem + ".fatbin")
        copied = core.copy_intermediates(k.keep("original"), k.keep(v), k.ptx_name, ptx_bytes)
        (d / "replay.sh").write_text(core.replay_script(exports, steps))
        (d / "swap.json").write_text(json.dumps({
            "variant": v, "ptx_in": str(ptx), "ptx_sha256": core.sha256_bytes(ptx_bytes),
            "copied_from": str(k.keep("original")), "copied": copied, "ship_packaging": ship,
            "steps": core.step_names(steps)}, indent=1) + "\n")
        log(f"{k.name}/{v}: {len(copied)} intermediates, {len(steps)} steps")
        info = container(d, f'bash -e {shlex.quote(str(d / "replay.sh"))}', [], args.cap)
        rc |= info.get("rc") != 0
    return rc


# ---------------------------------------------------------------------------------- verify

def short(name: str, n: int = 48) -> str:
    return name if len(name) <= n else name[:n] + "..."


def sass_of(cubin: pathlib.Path) -> dict:
    sys.path.insert(0, str(F))
    from fencecut import toolchain
    return core.fence_sites(toolchain.nvdisasm_functions(cubin, cap="6G"))


def p4_sass_problems(k: Kernel, pairs: list[str]) -> list[str]:
    """The sasspos problems P4 recorded (results/place*.jsonl, checks.sass.problems) for the
    entries of this kernel's corpus file, under the variant's first pair."""
    sys.path.insert(0, str(F / "scripts"))
    import p6_variants as pv
    op, mode = next((o, m) for (o, m), c in pv.CODE.items() if c == pairs[0])
    out = []
    for (entry, o, m), row in pv.load_rows(k.corpus_file).items():
        if (o, m) == (op, mode):
            out += ((row.get("checks") or {}).get("sass") or {}).get("problems") or []
    return out


def cmd_verify(args) -> int:
    k = Kernel(args.kernel, args.tag)
    sys.path.insert(0, str(F))
    vj = json.loads((k.p6 / "variants.json").read_text()) if (k.p6 / "variants.json").exists() else {"variants": []}
    shipped = ["base"] + [v["name"] for v in vj["variants"]]
    out: dict = {"kernel": k.name, "arch": k.arch, "source": k.source, "corpus_file": k.corpus_file,
                 "build": {}, "checks": {}, "variants": {}}
    gates: dict[str, bool] = {}
    for v in ["original", "aa", "corpus"] + shipped:
        d = k.dir(v)
        b = json.loads((d / "build.json").read_text())
        out["build"][v] = b
        gates[f"build_{v}"] = b.get("rc") == 0 and k.binary(v).exists()
    if not all(gates.values()):
        out["gates"] = gates
        (k.build / "verify.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(gates))
        return 1

    # PTX identity (container kept PTX vs corpus)
    pid = json.loads((k.build / "ptx_identity.json").read_text())
    out["checks"]["ptx_identity"] = pid
    gates["ptx_identity"] = core.ptx_accepted(pid)

    # A/A: the identity swap reproduces the original binary (and cubin) byte for byte
    aa = {"binary_equal": core.sha256(k.binary("aa")) == core.sha256(k.binary("original")),
          "cubin_equal": core.sha256(k.cubin("aa")) == core.sha256(k.cubin("original")),
          "binary_sha256": core.sha256(k.binary("original"))}
    out["checks"]["aa"] = aa
    gates["aa"] = aa["binary_equal"] and aa["cubin_equal"]
    # base: the kept PTX with the shipped packaging; the same cubin as nvcc's original
    out["checks"]["base"] = {"cubin_equal_original": core.sha256(k.cubin("base")) == core.sha256(k.cubin("original")),
                             "binary_sha256": core.sha256(k.binary("base"))}
    gates["base_cubin_equals_original"] = out["checks"]["base"]["cubin_equal_original"]

    # corpus swap: the corpus PTX (fencecut's place.jsonl input) assembles to the original's SASS,
    # instruction for instruction (only line info may differ)
    if k.binary("corpus").exists():
        from fencecut import toolchain
        a = toolchain.nvdisasm_functions(k.cubin("original"), cap="6G")
        b = toolchain.nvdisasm_functions(k.cubin("corpus"), cap="6G")
        same = {f: [i.text for i in a[f]] == [i.text for i in b.get(f, [])] for f in a}
        out["checks"]["corpus_sass"] = {"functions": len(a), "same_functions": sum(same.values()),
                                        "only_in_corpus": sorted(set(b) - set(a))[:5],
                                        "cubin_equal": core.sha256(k.cubin("corpus")) == core.sha256(k.cubin("original"))}
        gates["corpus_sass_equals_original"] = all(same.values()) and set(a) == set(b)

    # SASS per function, per variant
    sass = {v: sass_of(k.cubin(v)) for v in shipped}
    base = sass["base"]
    from fencecut import sasspos
    for v in shipped:
        e: dict = {"binary_sha256": core.sha256(k.binary(v)), "cubin_sha256": core.sha256(k.cubin(v)),
                   "ptx_sha256": core.sha256(k.keep(v) / k.ptx_name),
                   "binary_embeds_cubin": k.cubin(v).read_bytes() in k.binary(v).read_bytes(),
                   "fence_count": {f: s["fence_count"] for f, s in sass[v].items()}}
        gates[f"embeds_cubin_{v}"] = e["binary_embeds_cubin"]
        if v != "base":
            meta = next(x for x in vj["variants"] if x["name"] == v)
            e["pairs"] = meta["pairs"]
            want = meta.get("expected_sass") or {}
            per = {}
            for fn, w in want.items():
                got_in = base.get(fn, {}).get("fence_count")
                got_out = sass[v].get(fn, {}).get("fence_count")
                addrs = set(sass[v].get(fn, {}).get("fence_view_async", []))
                placed = set(w.get("fence_addrs") or [])
                row = {"record": w.get("fence_view_async"), "here": [got_in, got_out],
                       "count_match": w.get("fence_view_async") in (None, [got_in, got_out]),
                       "placed_addrs": sorted(placed), "addrs_match": placed <= addrs}
                per[fn] = row
            e["vs_placement_log"] = per
            gates[f"sass_counts_{v}"] = all(r["count_match"] for r in per.values())
            gates[f"sass_addrs_{v}"] = all(r["addrs_match"] for r in per.values())
            # functions the variant does not change must keep their SASS fence sites
            untouched = [fn for fn in base if fn not in want]
            e["untouched_same_fences"] = all(base[fn] == sass[v].get(fn) for fn in untouched)
            gates[f"sass_untouched_{v}"] = e["untouched_same_fences"]
            # sasspos: the position check of repair variants (every added fence a pair in its gap)
            # (a variant may name its parent, e.g. a repair of `stripped` in the follow-up; default base)
            if meta.get("operation_kind") == "repair" and meta.get("inserted"):
                parent = meta.get("parent", "base")
                try:
                    if parent == "base":
                        p_ptx, p_cubin = k.kept_ptx().read_text(), k.cubin("original")
                    else:
                        p_ptx = (F / next(x for x in vj["variants"] if x["name"] == parent)["ptx"]).read_text()
                        p_cubin = k.cubin(parent)
                    an = sasspos.anchors(p_ptx, (F / meta["ptx"]).read_text())
                    sp = sasspos.check(p_cubin, k.cubin(v), inserted=meta["inserted"],
                                       removed={}, anchors=an)
                    e["sasspos"] = {"ok": sp.ok, "problems": sp.problems[:20],
                                    "anchored": sorted(an), "parent": parent}
                except Exception as err:   # noqa: BLE001
                    e["sasspos"] = {"ok": False, "error": repr(err)}
                ok = e["sasspos"]["ok"]
                if not ok and e["sasspos"].get("problems") and parent == "base":
                    # P4 gates sasspos on every suite but CUTLASS, where it is report-only. A problem
                    # passes here only if P4 recorded the same problem for the same entry and pair
                    # (the SASS is then exactly what P4 saw); it is kept in verify.json and reported.
                    p4 = p4_sass_problems(k, meta["pairs"])
                    e["sasspos"]["p4_problems"] = p4[:20]
                    e["sasspos"]["matches_p4_report_only"] = sorted(e["sasspos"]["problems"]) == sorted(p4[:20])
                    ok = e["sasspos"]["matches_p4_report_only"]
                gates[f"sasspos_{v}"] = ok
        out["variants"][v] = e
    out["gates"] = gates
    out["ok"] = all(gates.values())
    (k.build / "verify.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"kernel": k.name, "ok": out["ok"],
                      "failed": [g for g, ok in gates.items() if not ok],
                      "fences": {v: {short(f): n for f, n in out["variants"][v]["fence_count"].items() if n}
                                 for v in shipped}}, indent=1))
    return 0 if out["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("original", cmd_original), ("ptxcheck", cmd_ptxcheck), ("swap", cmd_swap),
                     ("verify", cmd_verify), ("command", cmd_command)):
        p = sub.add_parser(name)
        p.add_argument("kernel")
        p.add_argument("--tag", help="build set: build/hw_<tag>/ and build/p6_<tag>/ instead of build/hw/ and "
                                     "build/p6/ (the P6 follow-up: --tag followup)")
        if name in ("original", "command"):
            p.add_argument("--define", action="append", default=[], metavar="NAME",
                           help="add -DNAME to the build (P7: --define FENCECUT_PROF, with --tag p7prof)")
        if name in ("original", "swap", "command"):
            p.add_argument("--cap", default="6g")
            p.add_argument("--solo", action="store_true", help="allow a cap above 6g (run alone)")
        if name == "swap":
            p.add_argument("variants", nargs="*")
        p.set_defaults(run=fn)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
