#!/usr/bin/env python3
"""Build the P7 Triton parts (personal/p7-plan.md, Part 4): layouts, A/A gate, variants, parts.

    free -m     # "available" >= 8000 MB
    H=/tmp/claude-1000/s/312083494567/scratchpad/heavy-locks
    HEAVY_LOCK_DIR=$H scripts/heavy.sh .venv/bin/python hw/triton/build.py layouts
    HEAVY_LOCK_DIR=$H scripts/heavy.sh .venv/bin/python hw/triton/build.py aa
    HEAVY_LOCK_DIR=$H scripts/heavy.sh .venv/bin/python hw/triton/build.py variants        # static fencecut outputs
    HEAVY_LOCK_DIR=$H scripts/heavy.sh .venv/bin/python hw/triton/build.py part --gpu h100 --round 1
    HEAVY_LOCK_DIR=$H scripts/heavy.sh .venv/bin/python hw/triton/build.py part --gpu b200 --round 2 \
        --variants build/p7/triton/variants.json
    .venv/bin/python hw/triton/build.py dry build/jobs/p7_parts/triton_h100     # light

Every ptxas / cuobjdump / fencecut call runs under scripts/capped.sh (6G); the whole script holds one
heavy.sh slot (run it through scripts/heavy.sh, one at a time).

Stages:
  layouts   per corpus kernel: the PTX `.entry` parameter list against Triton 3.9's signature
            expansion and against the parameter table of Triton's own cubin (trlayout);
            build/p7/triton/layouts.json
  aa        A/A gate: the corpus PTX assembled with Triton's saved ptxas argv
            (toolchain.ptxas_command) must reproduce Triton's saved cubin byte for byte (else: the
            SASS must be identical, recorded as such); build/p7/triton/aa.json
  variants  static fencecut outputs of every kernel (`fencecut repair|optimize --mode relaxed|strict
            --verify --ptxas`): build/p7/triton/variants/<kernel>/<short>.ptx and
            build/p7/triton/variants.json ({kernel: {short: {"ptx", "modes"}}}, identical outputs merged)
  part      one part dir build/jobs/p7_parts/<name>/ for a GPU (h100: the 4 sm_90a kernels; b200: the
            5 sm_100a kernels). Every kernel's original is Triton's saved cubin (after the A/A gate);
            --round 1 adds the profiling builds (build/p7/inst/triton/<kernel>.ptx +
            results/p7-profiles/triton/<kernel>/MAP.json, agent A's), --round 2 the variants of a
            variants.json. Every added PTX must have the original's `.entry` header, assemble with
            Triton's ptxas and pass the cubin parameter-table check; identical PTX is merged. Then
            run.py, trdrv.py, trlayout.py, trspec.py, trref.py, manifest.json, cubin/, maps/ and
            part.json (sha256 of every file, timeout_s); the tar.gz and base64 sizes and the expected
            runtime are printed
  dry       run the part's run.py --dry locally (no Triton launch; the echo kernel runs on the laptop
            GPU if there is one) and print the runtime estimate from its timings

The P7 follow-up (results/p7-prereg.md, Deviation 5) builds its parts with build_instrumented_part
(called by hw/p7/followup.py): per kernel, Triton's original, optional extra shapes, and any number of
instrumented builds (a profiling copy or at-fences builds), each with its MAP.json and shapes; the
worker runs them in run.py's step 3 and writes OUT/<profile_root>/triton/<name_arch>/<gpu>.<shape>.json.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import trlayout  # noqa: E402
import trspec  # noqa: E402
from fencecut import toolchain  # noqa: E402

CORPUS = ROOT / "corpus" / "out" / "triton"
BUILD = ROOT / "build" / "p7" / "triton"
PARTS = ROOT / "build" / "jobs" / "p7_parts"
INST = ROOT / "build" / "p7" / "inst" / "triton"
MAPS = ROOT / "results" / "p7-profiles" / "triton"
CAPPED = [str(ROOT / "scripts" / "capped.sh"), "-m", "6G"]
FENCECUT = str(ROOT / ".venv" / "bin" / "fencecut")
GPU_ARCH = {"h100": "sm_90a", "b200": "sm_100a"}
GPU_CC = {"h100": [9, 0], "b200": [10, 0]}
SHIP = ["run.py", "trdrv.py", "trlayout.py", "trspec.py", "trref.py"]
SEEDS = {"check": [7000, 7001], "profile": [7000, 7000, 7001], "bitexact": [7000, 7001, 7002]}
ROUNDS = 3
STATIC_MODES = {"rr": ("repair", "relaxed"), "rs": ("repair", "strict"), "or": ("optimize", "relaxed"),
                "os": ("optimize", "strict")}
PAYLOAD_LIMIT = 10 * 1000 * 1000
MAX_PART_TIMEOUT_S = 300


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    return str(pathlib.Path(p).resolve().relative_to(ROOT))


def kernels(gpu: str | None = None) -> list[str]:
    names = sorted(p.stem for p in CORPUS.glob("*.ptx"))
    return [n for n in names if gpu is None or n.endswith("." + GPU_ARCH[gpu])]


def meta(kernel: str) -> dict:
    return json.loads((CORPUS / f"{kernel}.json").read_text())


def argv_of(kernel: str) -> list[str]:
    cf = next(c for c in toolchain.corpus_files(ROOT / "corpus" / "out", suites=["triton"])
              if c.path.name == f"{kernel}.ptx")
    return toolchain.ptxas_command(cf)


def layout(kernel: str, ptx_text: str | None = None, cubin: bytes | None = None) -> dict:
    m = meta(kernel)
    ptx_text = ptx_text if ptx_text is not None else (CORPUS / f"{kernel}.ptx").read_text()
    name, params = trlayout.parse_entry(ptx_text)
    if name != m["entry"]:
        raise ValueError(f"{kernel}: .entry {name} != metadata entry {m['entry']}")
    slots = trlayout.check_layout(params, m["signature"], m["metadata"]["tensordesc_meta"])
    out = {"entry": name, "params": len(slots), "summary": trlayout.summary(slots),
           "slots": [s.__dict__ for s in slots], "reqntid": trlayout.reqntid(ptx_text)}
    if out["reqntid"] not in (None, 32 * m["metadata"]["num_warps"]):
        raise ValueError(f"{kernel}: .reqntid {out['reqntid']} != 32 x {m['metadata']['num_warps']}")
    if cubin is not None:
        t = trlayout.kparams(cubin, name)
        bad = trlayout.check_kparams(slots, t)
        out["kparams"] = {"cbank_base": t["cbank_base"], "cbank_size": t["cbank_size"],
                          "offsets": [k.offset for k in t["params"]], "problems": bad}
        if bad:
            raise ValueError(f"{kernel}: cubin parameter table: {bad}")
    return out


# ---------------------------------------------------------------- stages

def stage_layouts() -> dict:
    out = {}
    for k in kernels():
        out[k] = layout(k, cubin=(CORPUS / f"{k}.cubin").read_bytes())
        print(f"{k:34s} {out[k]['params']:2d} params, cbank {out[k]['kparams']['cbank_size']} B: {out[k]['summary']}")
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "layouts.json").write_text(json.dumps(out, indent=1))
    return out


def sass_equal(a: pathlib.Path, b: pathlib.Path) -> bool:
    return toolchain.sass_functions(a, cap="6G") == toolchain.sass_functions(b, cap="6G")


def assemble(kernel: str, text: str, name: str) -> tuple[pathlib.Path, dict]:
    arch = kernel.split(".")[1]
    res = toolchain.assemble(text, arch, BUILD / "asm" / kernel, argv=argv_of(kernel), cap="6G", name=name)
    if not res.ok:
        raise SystemExit(f"{kernel} {name}: ptxas failed (rc {res.returncode})\n{res.stderr[-2000:]}")
    return res.cubin, {"registers": res.registers, "spills": res.spills, "seconds": res.seconds}


def aa_one(kernel: str) -> dict:
    cubin, info = assemble(kernel, (CORPUS / f"{kernel}.ptx").read_text(), "aa")
    saved = CORPUS / f"{kernel}.cubin"
    same = cubin.read_bytes() == saved.read_bytes()
    rec = {"byte_identical": same, "ours_sha256": sha(cubin), "triton_sha256": sha(saved),
           "ptxas": argv_of(kernel), **info}
    rec["sass_identical"] = True if same else sass_equal(cubin, saved)
    rec["ok"] = rec["byte_identical"] or rec["sass_identical"]
    return rec


def stage_aa(names=None) -> dict:
    out = {}
    for k in names or kernels():
        out[k] = aa_one(k)
        print(f"{k:34s} byte-identical {out[k]['byte_identical']}  SASS-identical {out[k]['sass_identical']}  "
              f"regs {out[k]['registers']}")
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "aa.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | out, indent=1))
    return out


def stage_variants(names=None) -> dict:
    """Static fencecut outputs (repair/optimize x relaxed/strict), merged when identical."""
    out = {}
    for k in names or kernels():
        src = CORPUS / f"{k}.ptx"
        kdir = BUILD / "variants" / k
        kdir.mkdir(parents=True, exist_ok=True)
        original = src.read_text()
        texts, rows = {}, {}
        for short, (op, mode) in STATIC_MODES.items():
            dst = kdir / f"{short}.ptx"
            table = kdir / f"{short}.jsonl"
            table.unlink(missing_ok=True)
            cmd = [*CAPPED, FENCECUT, op, str(src), "-o", str(dst), "--mode", mode, "--verify", "--ptxas",
                   "--table", str(table)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            (kdir / f"{short}.log").write_text(f"$ {' '.join(cmd)}\nrc={res.returncode}\n{res.stdout}\n{res.stderr}")
            if res.returncode != 0 or not dst.exists():
                print(f"{k:34s} {short}: fencecut rc={res.returncode} (see {rel(kdir / (short + '.log'))})")
                continue
            row = json.loads(table.read_text().splitlines()[-1])
            checks = row.get("checks", {})
            ok = all(checks.get(c, {}).get("ok", False) for c in ("diff", "rerun", "forbidden", "ptxas"))
            rows[short] = {"op": op, "mode": mode, "fences": row.get("fences"), "added": len(row.get("added", [])),
                           "removed": len(row.get("removed", [])), "guarded": row.get("guarded"),
                           "cost": row.get("cost"), "verify_ok": ok}
            texts[short] = dst.read_text()
        distinct = {}
        for short, text in texts.items():
            if text == original:
                rows[short]["same_as"] = "original"
                continue
            same = next((d for d, t in distinct.items() if t == text), None)
            if same is None:
                distinct[short] = text
            else:
                rows[short]["same_as"] = same
        out[k] = {d: {"ptx": rel(kdir / f"{d}.ptx"),
                      "modes": [f"{STATIC_MODES[s][0]}:{STATIC_MODES[s][1]}" for s in texts
                                if s == d or rows[s].get("same_as") == d],
                      "verify_ok": rows[d]["verify_ok"], "fences": rows[d]["fences"], "guarded": rows[d]["guarded"]}
                  for d in distinct}
        print(f"{k:34s} distinct variants {list(distinct)}  "
              + "  ".join(f"{s}:+{r['added']}/-{r['removed']} g{r['guarded']} ok={r['verify_ok']}"
                          + (f"={r['same_as']}" if r.get("same_as") else "") for s, r in rows.items()))
    path = BUILD / "variants.static.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | out, indent=1))
    return out


# ---------------------------------------------------------------- round-2 candidates

CANDIDATES = ROOT / "build" / "p7" / "r2-candidates.json"
STATIC_LABEL = {"rr": "repair/relaxed", "rs": "repair/strict", "or": "optimize/relaxed", "os": "optimize/strict"}


def _vname(c: dict, taken: set) -> str:
    """A readable variant name from an output's labels: rep-relaxed, opt-at-use, prof-rep-strict, ..."""
    order = {"relaxed": 0, "strict": 1, "at-use": 2, "at-use+hoist": 3}
    pref = lambda l: order.get(l.split("@")[0].split("/", 1)[1], 9)
    plain = sorted((l for l in c["labels"] if "@" not in l), key=pref)
    lab = (plain or sorted(c["labels"], key=pref))[0].split("@")[0]
    op, mode = lab.split("/", 1)
    base = ("" if plain else "prof-") + {"repair": "rep", "optimize": "opt"}.get(op, op) + "-" + mode
    base = base.replace("+", "p")
    return base if base not in taken else f"{base}-{c['sha256'][:8]}"


def stage_candidates(extras: bool) -> dict:
    """variants.json from build/p7/r2-candidates.json: every distinct output that differs from the
    input, named from its labels (all labels kept). Every file's sha256 is checked; each static
    output of `build.py variants` whose label appears among the candidates must have the candidate's
    sha256 (a mismatch is an error, never replaced). Static outputs whose operation P7 did not place
    are kept as extras ("in_candidates": false) unless --no-extras."""
    cand = json.loads(CANDIDATES.read_text())
    static = json.loads((BUILD / "variants.static.json").read_text())
    out, problems, report = {}, [], {}
    for key, outs in cand.items():
        if not key.startswith("triton/"):
            continue
        k = key.split("/", 1)[1]
        src_sha = sha(CORPUS / f"{k}.ptx")
        ent, taken = {}, set()
        by_label = {}
        for c in outs:
            got = sha(ROOT / c["ptx"])
            if got != c["sha256"]:
                problems.append(f"{k}: {c['ptx']} sha256 {got[:12]} != listed {c['sha256'][:12]}")
            for l in c["labels"]:
                by_label[l] = c["sha256"]
            if c["same_as_input"] or got == src_sha:
                if not c["same_as_input"]:
                    problems.append(f"{k}: {c['ptx']} equals the input but same_as_input is false")
                continue
            name = _vname(c, taken)
            taken.add(name)
            ent[name] = {"ptx": c["ptx"], "sha256": c["sha256"], "modes": list(c["labels"]), "labels": list(c["labels"]),
                         "static": c["static"], "profiled": c["profiled"], "profile_only": c["profile_only"],
                         "in_candidates": True}
        # the static outputs (all four modes, merged ones included) against the candidates' labels
        checks = []
        for short, rec in static.get(k, {}).items():
            h = sha(ROOT / rec["ptx"])
            for m in rec["modes"]:
                lab = m.replace(":", "/")
                if lab in by_label:
                    ok = by_label[lab] == h
                    checks.append((lab, ok))
                    if not ok:
                        problems.append(f"{k}: static {short} ({lab}) sha256 {h[:12]} != candidate {by_label[lab][:12]}")
            if extras and h not in {e["sha256"] for e in ent.values()} and not any(m.replace(":", "/") in by_label
                                                                                   for m in rec["modes"]):
                name = "x" + "-".join(m.replace("optimize:", "opt-").replace("repair:", "rep-") for m in rec["modes"])
                ent[name] = {"ptx": rec["ptx"], "sha256": h, "modes": [f"static {m} (not in r2-candidates)" for m in rec["modes"]],
                             "labels": [], "static": True, "profiled": False, "profile_only": False,
                             "in_candidates": False}
        # static modes the candidates say equal the input must equal the input here too
        for m, lab in STATIC_LABEL.items():
            if lab in by_label and by_label[lab] == src_sha:
                mine = [s for s, r in static.get(k, {}).items() if any(x.replace(":", "/") == lab for x in r["modes"])]
                checks.append((lab + " = input", not mine))
                if mine:
                    problems.append(f"{k}: candidates say {lab} equals the input, static variant {mine} differs")
        out[k] = ent
        report[k] = {"variants": {n: (e["sha256"][:16], e["labels"] or e["modes"]) for n, e in ent.items()},
                     "static_checks": checks}
        print(f"{k:34s} {len(ent)} variants: " + ", ".join(
            f"{n}={e['sha256'][:12]}{'' if e['in_candidates'] else ' (extra)'}" for n, e in ent.items())
              + f"   static label checks {sum(ok for _, ok in checks)}/{len(checks)} ok")
    if problems:
        raise SystemExit("candidates refused:\n  " + "\n  ".join(problems))
    (BUILD / "variants.json").write_text(json.dumps(out, indent=1))
    (BUILD / "candidates-check.json").write_text(json.dumps(report, indent=1))
    return out


# ---------------------------------------------------------------- part

PROF_DECL = re.compile(r"\.global\s+\.align\s+\d+\s+\.(u64|b64|b8)\s+([\w$]+)\[(\d+)\]")


def fva(cubin: pathlib.Path, entry: str) -> int:
    return sum("FENCE.VIEW.ASYNC" in s for s in toolchain.sass_functions(cubin, cap="6G").get(entry, []))


def check_added(kernel: str, text: str, what: str) -> None:
    orig = (CORPUS / f"{kernel}.ptx").read_text()
    if trlayout.entry_header(text) != trlayout.entry_header(orig):
        raise SystemExit(f"{kernel} {what}: the .entry parameter list differs from the original's")


def profile_build(kernel: str, inst_dir: pathlib.Path, map_dir: pathlib.Path) -> dict | None:
    ptx, mp = inst_dir / f"{kernel}.ptx", map_dir / kernel / "MAP.json"
    if not ptx.exists() or not mp.exists():
        return None
    text = ptx.read_text()
    check_added(kernel, text, "profiling build")
    cmap = json.loads(mp.read_text())
    src = CORPUS / f"{kernel}.ptx"
    problems = []
    if cmap.get("sha256") != sha(src):
        problems.append(f"MAP sha256 {str(cmap.get('sha256'))[:12]} is not the corpus PTX's {sha(src)[:12]}")
    m = [x for x in PROF_DECL.finditer(text) if x.group(2) == cmap.get("symbol")]
    if len(m) != 1:
        problems.append(f"{len(m)} declarations of {cmap.get('symbol')} in the instrumented PTX")
    else:
        t, n = m[0].group(1), int(m[0].group(3))
        slots = n // 8 if t == "b8" else n
        if slots < int(cmap["capacity"]):
            problems.append(f"{cmap['symbol']} holds {slots} slots < capacity {cmap['capacity']}")
    if not cmap.get("counters"):
        problems.append("MAP.json has no counters")
    if problems:
        raise SystemExit(f"{kernel} profiling build refused: {problems}")
    cubin, info = assemble(kernel, text, "inst")
    layout(kernel, text, cubin.read_bytes())
    return {"ptx": rel(ptx), "ptx_sha256": sha(ptx), "map": mp, "map_sha256": sha(mp), "cubin_path": cubin,
            "symbol": cmap["symbol"], "capacity": cmap["capacity"], "counters": len(cmap["counters"]), **info}


def build_part(gpu: str, round_: int, variants_json: pathlib.Path | None, inst_dir: pathlib.Path,
               map_dir: pathlib.Path, name: str | None, only: list[str] | None, timeout_s: int | None,
               require_profile: bool) -> pathlib.Path:
    names = [k for k in kernels(gpu) if not only or k in only]
    pname = name or (f"triton_{gpu}" if round_ == 1 else f"triton_{gpu}_r2")
    rname = name or ("triton" if round_ == 1 else "triton_r2")   # the result file OUT/<rname>.json
    vj = json.loads(variants_json.read_text()) if (round_ == 2 and variants_json) else {}
    aa = stage_aa(names)
    bad = [k for k in names if not aa[k]["ok"]]
    if bad:
        raise SystemExit(f"A/A gate failed for {bad}: refusing to package")
    man = {"part": pname, "gpu": gpu, "cc": GPU_CC[gpu], "round": round_, "seeds": SEEDS, "rounds": ROUNDS,
           "note": ("P7 round 1: Triton originals checked, then their profiling builds" if round_ == 1 else
                    "P7 round 2: fencecut variants of Triton kernels, bitwise against the original"),
           "kernels": {}}
    files, notes = {}, []
    for k in names:
        m = meta(k)
        src = CORPUS / f"{k}.ptx"
        ent = {"meta": {"kernel": m["kernel"], "signature": m["signature"], "constants": m["constants"],
                        "metadata": {kk: m["metadata"][kk] for kk in ("name", "num_warps", "shared", "tmem_size",
                                                                     "tensordesc_meta", "num_ctas", "arch")}},
               "entry": m["entry"], "entry_header": trlayout.entry_header(src.read_text()),
               "reqntid": trlayout.reqntid(src.read_text()), "source_ptx": rel(src), "source_ptx_sha256": sha(src),
               "shapes": trspec.SHAPES[trspec.family(m)], "variants": {}, "profile": None}
        for shape in ent["shapes"]:   # every plan must build (shape constraints, strides)
            trspec.plan(ent["meta"], shape["args"])
        layout(k, cubin=(CORPUS / f"{k}.cubin").read_bytes())
        files[f"cubin/{k}.original.cubin"] = CORPUS / f"{k}.cubin"
        ent["variants"]["original"] = {"cubin": f"cubin/{k}.original.cubin", "sha256": sha(CORPUS / f"{k}.cubin"),
                                       "modes": [], "fences_added": 0, "aa": "byte-identical" if aa[k]["byte_identical"]
                                       else "SASS-identical", "fence_view_async": fva(CORPUS / f"{k}.cubin", m["entry"])}
        if round_ == 1:
            pb = profile_build(k, inst_dir, map_dir)
            if pb is None:
                msg = f"{k}: no profiling build in {rel(inst_dir)} / {rel(map_dir)}"
                if require_profile:
                    raise SystemExit(msg)
                notes.append(msg + " (originals only)")
            else:
                files[f"cubin/{k}.profile.cubin"] = pb["cubin_path"]
                files[f"maps/{k}.MAP.json"] = pb["map"]
                ent["profile"] = {"cubin": f"cubin/{k}.profile.cubin", "sha256": sha(pb["cubin_path"]),
                                  "map": f"maps/{k}.MAP.json", "map_sha256": pb["map_sha256"], "ptx": pb["ptx"],
                                  "ptx_sha256": pb["ptx_sha256"], "symbol": pb["symbol"], "capacity": pb["capacity"],
                                  "counters": pb["counters"], "registers": pb["registers"], "spills": pb["spills"]}
        else:
            texts = {"original": src.read_text()}
            for short, v in vj.get(k, {}).items():
                text = (ROOT / v["ptx"]).read_text()
                same = next((s for s, t in texts.items() if t == text), None)
                if same is not None:
                    notes.append(f"{k}: variant {short} is identical to {same}: merged")
                    if same != "original":
                        ent["variants"][same]["modes"] += v.get("modes", [])
                    continue
                if v.get("verify_ok") is False:
                    raise SystemExit(f"{k} {short}: fencecut's own verification failed; refusing to ship it")
                check_added(k, text, f"variant {short}")
                cubin, info = assemble(k, text, short)
                layout(k, text, cubin.read_bytes())
                texts[short] = text
                files[f"cubin/{k}.{short}.cubin"] = cubin
                ent["variants"][short] = {"cubin": f"cubin/{k}.{short}.cubin", "sha256": sha(cubin),
                                          "ptx": v["ptx"], "ptx_sha256": sha(ROOT / v["ptx"]),
                                          "modes": list(v.get("modes", [])), "fences": v.get("fences"),
                                          "guarded": v.get("guarded"), "fence_view_async": fva(cubin, m["entry"]),
                                          "registers": info["registers"], "spills": info["spills"]}
            if len(ent["variants"]) == 1:
                notes.append(f"{k}: no variant differs from the original (bit-exact phase skipped)")
        man["kernels"][k] = ent
    est = estimate(man)
    timeout = timeout_s or min(MAX_PART_TIMEOUT_S, max(60, int(math.ceil(2 * est["total_s"] + 30))))
    man["budget_s"] = max(30, timeout - 20)
    man["expected_s"] = est
    part = PARTS / pname
    if part.exists():
        shutil.rmtree(part)
    (part / "cubin").mkdir(parents=True)
    for f in SHIP:
        shutil.copy2(HERE / f, part / f)
    for dst, srcp in files.items():
        (part / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(srcp, part / dst)
    (part / "manifest.json").write_text(json.dumps(man, indent=1))
    listing = {str(p.relative_to(part)): sha(p) for p in sorted(part.rglob("*"))
               if p.is_file() and p.name != "part.json" and "__pycache__" not in p.parts}
    (part / "part.json").write_text(json.dumps({"name": rname, "gpu": gpu, "timeout_s": timeout, "files": listing},
                                               indent=1))
    packed = pack(part)
    b64 = len(base64.b64encode(packed))
    raw = sum(p.stat().st_size for p in part.rglob("*") if p.is_file())
    print(f"\npart {rel(part)}: {len(listing)} files, {raw / 1e6:.2f} MB raw, {len(packed) / 1e6:.2f} MB tar.gz, "
          f"{b64 / 1e6:.2f} MB base64 (limit {PAYLOAD_LIMIT / 1e6:.0f} MB for the whole bundle)")
    print(f"kernels: " + ", ".join(f"{k} [{', '.join(e['variants'])}{', profile' if e['profile'] else ''}]"
                                  for k, e in man["kernels"].items()))
    print(f"expected runtime {est['total_s']:.0f} s (model; `build.py dry` refines it), timeout_s {timeout}, "
          f"worker budget {man['budget_s']} s")
    for n in notes:
        print("note:", n)
    if b64 > PAYLOAD_LIMIT:
        raise SystemExit("refused: the part alone exceeds the payload limit")
    return part


# ---------------------------------------------------------------- instrumented part (P7 follow-up)

def instrumented_build(kernel: str, label: str, spec: dict, original_cubin: pathlib.Path) -> tuple[pathlib.Path, dict]:
    """Gate and assemble one instrumented build of `kernel`. spec: {"ptx", "map", "source" (the PTX the
    map was made from: the corpus PTX for a profiling copy, the placed output for an at-fences build),
    "kind" ("profile" | "at_fences"), "shapes", "name_arch", optional "expect_cubin_sha256"}.
    Gates: the map was made from `source` (MAP sha256), its counters fit the capacity and the array
    is declared with enough slots; the .entry header is the original's; Triton's ptxas assembles it
    and the cubin's parameter table matches the layout; no FENCE.VIEW.ASYNC is lost against the
    source's cubin (the original's for a profiling copy); the cubin is the expected one if given."""
    ptx, mp, src = ROOT / spec["ptx"], ROOT / spec["map"], ROOT / spec["source"]
    text = ptx.read_text()
    check_added(kernel, text, label)
    cmap = json.loads(mp.read_text())
    problems = []
    if cmap.get("sha256") != sha(src):
        problems.append(f"MAP sha256 {str(cmap.get('sha256'))[:12]} is not {spec['source']}'s {sha(src)[:12]}")
    if spec["kind"] == "at_fences" and cmap.get("mode") != "at_fences":
        problems.append(f"MAP mode {cmap.get('mode')!r} is not at_fences")
    if spec["kind"] == "profile" and src != CORPUS / f"{kernel}.ptx":
        problems.append("a profiling copy's source must be the corpus PTX")
    n = max((c["i"] for c in cmap.get("counters", [])), default=-1) + 1
    if n == 0 or n > int(cmap["capacity"]):
        problems.append(f"{n} counters for a capacity of {cmap['capacity']}")
    m = [x for x in PROF_DECL.finditer(text) if x.group(2) == cmap.get("symbol")]
    if len(m) != 1:
        problems.append(f"{len(m)} declarations of {cmap.get('symbol')} in the instrumented PTX")
    else:
        t, size = m[0].group(1), int(m[0].group(3))
        if (size // 8 if t == "b8" else size) < int(cmap["capacity"]):
            problems.append(f"{cmap['symbol']} holds fewer slots than capacity {cmap['capacity']}")
    if problems:
        raise SystemExit(f"{kernel} {label} refused: {problems}")
    cubin, info = assemble(kernel, text, label)
    layout(kernel, text, cubin.read_bytes())
    entry = meta(kernel)["entry"]
    if spec["kind"] == "profile":
        base_cubin = original_cubin
    else:
        base_cubin, _ = assemble(kernel, src.read_text(), f"{label}.source")
        layout(kernel, src.read_text(), base_cubin.read_bytes())
    f_inst, f_base = fva(cubin, entry), fva(base_cubin, entry)
    if f_inst < f_base:
        raise SystemExit(f"{kernel} {label}: the instrumented cubin has {f_inst} FENCE.VIEW.ASYNC < {f_base}")
    if spec.get("expect_cubin_sha256") and sha(cubin) != spec["expect_cubin_sha256"]:
        raise SystemExit(f"{kernel} {label}: cubin {sha(cubin)[:12]} != expected {spec['expect_cubin_sha256'][:12]}")
    return cubin, {"ptx": spec["ptx"], "ptx_sha256": sha(ptx), "source": spec["source"], "source_sha256": sha(src),
                   "map_sha256": sha(mp), "symbol": cmap["symbol"], "capacity": int(cmap["capacity"]), "counters": n,
                   "mode": cmap.get("mode"), "fence_view_async": f_inst, "source_fence_view_async": f_base,
                   "registers": info["registers"], "spills": info["spills"]}


def build_instrumented_part(spec: dict, timeout_s: int | None = None) -> pathlib.Path:
    """A part of Triton originals and instrumented builds (module docstring). spec: {"name" (the part
    dir and its result file), "gpu", "profile_root", "note", "kernels": {kernel: {"extra_shapes":
    [{"name", "args"}], "instrumented": {label: instrumented_build spec}}}}."""
    gpu, pname = spec["gpu"], spec["name"]
    names = list(spec["kernels"])
    bad = [k for k in names if k not in kernels(gpu)]
    if bad:
        raise SystemExit(f"{bad}: not {gpu} kernels")
    aa = stage_aa(names)
    bad = [k for k in names if not aa[k]["ok"]]
    if bad:
        raise SystemExit(f"A/A gate failed for {bad}: refusing to package")
    man = {"part": pname, "gpu": gpu, "cc": GPU_CC[gpu], "round": 3, "seeds": SEEDS, "rounds": ROUNDS,
           "note": spec.get("note", "P7 follow-up: Triton originals, then instrumented builds"),
           "profile_root": spec["profile_root"], "kernels": {}}
    files = {}
    for k, ks in spec["kernels"].items():
        m = meta(k)
        src = CORPUS / f"{k}.ptx"
        shapes = trspec.SHAPES[trspec.family(m)] + list(ks.get("extra_shapes", []))
        if len({s["name"] for s in shapes}) != len(shapes):
            raise SystemExit(f"{k}: duplicate shape names")
        ent = {"meta": {"kernel": m["kernel"], "signature": m["signature"], "constants": m["constants"],
                        "metadata": {kk: m["metadata"][kk] for kk in ("name", "num_warps", "shared", "tmem_size",
                                                                     "tensordesc_meta", "num_ctas", "arch")}},
               "entry": m["entry"], "entry_header": trlayout.entry_header(src.read_text()),
               "reqntid": trlayout.reqntid(src.read_text()), "source_ptx": rel(src), "source_ptx_sha256": sha(src),
               "shapes": shapes, "variants": {}, "profile": None, "instrumented": {}}
        for shape in shapes:
            trspec.plan(ent["meta"], shape["args"])
        orig = CORPUS / f"{k}.cubin"
        layout(k, cubin=orig.read_bytes())
        files[f"cubin/{k}.original.cubin"] = orig
        ent["variants"]["original"] = {"cubin": f"cubin/{k}.original.cubin", "sha256": sha(orig), "modes": [],
                                       "fences_added": 0, "aa": "byte-identical" if aa[k]["byte_identical"]
                                       else "SASS-identical", "fence_view_async": fva(orig, m["entry"])}
        for label, isp in ks["instrumented"].items():
            if label in ("original", "profile") or not label.replace("_", "").isalnum():
                raise SystemExit(f"{k}: bad instrumented label {label!r}")
            unknown = set(isp["shapes"]) - {s["name"] for s in shapes}
            if unknown:
                raise SystemExit(f"{k} {label}: unknown shapes {sorted(unknown)}")
            cubin, info = instrumented_build(k, label, isp, orig)
            files[f"cubin/{k}.{label}.cubin"] = cubin
            files[f"maps/{k}.{label}.MAP.json"] = ROOT / isp["map"]
            ent["instrumented"][label] = {"cubin": f"cubin/{k}.{label}.cubin", "sha256": sha(cubin),
                                          "map": f"maps/{k}.{label}.MAP.json", "kind": isp["kind"],
                                          "name_arch": isp["name_arch"], "shapes": list(isp["shapes"]),
                                          "require_bitwise": True, **info}
        man["kernels"][k] = ent
    est = estimate(man)
    timeout = timeout_s or min(MAX_PART_TIMEOUT_S, max(60, int(math.ceil(2 * est["total_s"] + 30))))
    man["budget_s"] = max(30, timeout - 20)
    man["expected_s"] = est
    part = PARTS / pname
    if part.exists():
        shutil.rmtree(part)
    (part / "cubin").mkdir(parents=True)
    for f in SHIP:
        shutil.copy2(HERE / f, part / f)
    for dst, srcp in files.items():
        (part / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(srcp, part / dst)
    (part / "manifest.json").write_text(json.dumps(man, indent=1))
    listing = {str(p.relative_to(part)): sha(p) for p in sorted(part.rglob("*"))
               if p.is_file() and p.name != "part.json" and "__pycache__" not in p.parts}
    (part / "part.json").write_text(json.dumps({"name": pname, "gpu": gpu, "timeout_s": timeout, "files": listing},
                                               indent=1))
    packed = pack(part)
    print(f"part {rel(part)}: {len(listing)} files, {len(packed) / 1e6:.2f} MB tar.gz; expected {est['total_s']:.0f} s "
          f"(model), timeout_s {timeout}")
    for k, e in man["kernels"].items():
        print(f"  {k}: shapes {[s['name'] for s in e['shapes']]}; " + "; ".join(
            f"{lab} ({x['kind']}, {x['counters']} counters, FVA {x['source_fence_view_async']}->{x['fence_view_async']}, "
            f"regs {x['registers']}) at {x['shapes']}" for lab, x in e["instrumented"].items()))
    if len(base64.b64encode(packed)) > PAYLOAD_LIMIT:
        raise SystemExit("refused: the part alone exceeds the payload limit")
    return part


def pack(d: pathlib.Path) -> bytes:
    """tar.gz as runpod/client.py packs a bundle (for the size estimate)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for path in sorted(d.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                info = tar.gettarinfo(path, str(path.relative_to(d)))
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with path.open("rb") as f:
                    tar.addfile(info, f)
    return buf.getvalue()


# ---------------------------------------------------------------- runtime estimate

# Worker-side costs (conservative): pageable copies at 3 GB/s, compare + hash at 1 GB/s, 3 ms per
# launch (memset, launch, event, sync, Python), 0.1 s per module load, 1 s per echo JIT, 3 s driver init;
# input generation and references from the dry run when given (x2 for a slower worker CPU), else a model.
COPY_BPS, CMP_BPS, LAUNCH_S, LOAD_S, ECHO_S, INIT_S = 3e9, 1e9, 0.003, 0.1, 1.0, 3.0


def estimate(man: dict, dry: dict | None = None) -> dict:
    per = {}
    for k, e in man["kernels"].items():
        nv = len(e["variants"])
        inst = e.get("instrumented") or {}
        t = LOAD_S * (nv + (1 if e["profile"] else 0) + len(inst)) + ECHO_S
        for shape in e["shapes"]:
            p = trspec.plan(e["meta"], shape["args"])
            inb = sum(trspec.nbytes(p, x) for x, (_, _, kind) in p["tensors"].items() if kind != "out")
            outb = sum(trspec.nbytes(p, x) for x in p["outputs"])
            d = (dry or {}).get(k, {}).get(shape["name"])
            gen = 2 * d["inputs_s"] if d else inb / 2e8
            ref = 2 * d["reference_s"] if d else (0.05 if p["family"] == "matmul" else 1.5 * p["args"]["N_CTX"] / 2048)
            launch = LAUNCH_S + outb / COPY_BPS + outb / CMP_BPS
            upload = inb / COPY_BPS + gen
            seeds = man["seeds"]
            t += len(seeds["check"]) * (upload + ref + 2 * launch)
            if e["profile"]:
                t += len(seeds["profile"]) * (upload + launch)
            for spec in inst.values():
                if shape["name"] in spec["shapes"]:
                    t += len(seeds["profile"]) * (upload + launch)
            if nv > 1:
                t += len(seeds["bitexact"]) * (upload + man["rounds"] * (nv + 1) * launch)
        per[k] = round(t, 1)
    return {"per_kernel_s": per, "total_s": round(INIT_S + sum(per.values()), 1)}


def stage_dry(part: pathlib.Path) -> dict:
    out = BUILD / "dry" / part.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    res = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=part, capture_output=True, text=True)
    pj = json.loads((part / "part.json").read_text())
    rpath = out / f"{pj['name']}.json"
    if res.returncode != 0 or not rpath.exists():
        raise SystemExit(f"dry run failed (rc {res.returncode}):\n{res.stdout[-2000:]}\n{res.stderr[-3000:]}")
    r = json.loads(rpath.read_text())
    man = json.loads((part / "manifest.json").read_text())
    dry = {k: rec.get("dry", {}) for k, rec in r["kernels"].items()}
    est = estimate(man, dry)
    print(json.dumps(r["summary"], indent=1))
    for k, rec in r["kernels"].items():
        for s, d in rec.get("dry", {}).items():
            print(f"{k:34s} {s:16s} grid {d['grid']} tiles {d['tiles']:4d} inputs {d['inputs_s']:.2f} s "
                  f"reference {d['reference_s']:.2f} s echo {(d['echo'] or {}).get('ok')}")
    print(f"expected runtime (dry timings x2): {est['total_s']:.0f} s; part timeout_s {pj['timeout_s']}")
    print(f"dry result: {rpath}")
    return {"result": r, "estimate": est}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("layouts", "aa", "variants", "candidates", "part", "dry"))
    ap.add_argument("--no-extras", action="store_true", help="candidates: only the outputs of r2-candidates.json")
    ap.add_argument("target", nargs="?", help="dry: the part dir")
    ap.add_argument("--gpu", choices=("h100", "b200"))
    ap.add_argument("--round", type=int, choices=(1, 2), default=1)
    ap.add_argument("--variants", type=pathlib.Path, help="round 2: variants.json {kernel: {short: {ptx, modes}}}")
    ap.add_argument("--inst-dir", type=pathlib.Path, default=INST)
    ap.add_argument("--map-dir", type=pathlib.Path, default=MAPS)
    ap.add_argument("--name", help="part dir name (default triton_<gpu> / triton_<gpu>_r2)")
    ap.add_argument("--kernels", nargs="*", help="subset of the GPU's kernels")
    ap.add_argument("--timeout-s", type=int, help="part timeout (default: 2 x the estimate + 30, 60..300)")
    ap.add_argument("--require-profile", action="store_true", help="round 1: refuse a kernel without a profiling build")
    args = ap.parse_args()
    if args.stage == "layouts":
        stage_layouts()
    elif args.stage == "aa":
        out = stage_aa(args.kernels)
        print("A/A:", "all byte-identical" if all(r["byte_identical"] for r in out.values()) else
              {k: r for k, r in out.items() if not r["byte_identical"]})
    elif args.stage == "candidates":
        stage_candidates(not args.no_extras)
    elif args.stage == "variants":
        stage_variants(args.kernels)
    elif args.stage == "part":
        if not args.gpu:
            ap.error("part needs --gpu")
        if args.round == 2 and not args.variants:
            ap.error("--round 2 needs --variants (e.g. build/p7/triton/variants.json)")
        build_part(args.gpu, args.round, args.variants, args.inst_dir, args.map_dir, args.name, args.kernels,
                   args.timeout_s, args.require_profile)
    elif args.stage == "dry":
        if not args.target:
            ap.error("dry needs the part dir")
        stage_dry(pathlib.Path(args.target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
