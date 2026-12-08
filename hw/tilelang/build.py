#!/usr/bin/env python3
"""Build the TileLang part of the P6 production-kernel run (plan p6-plan.md, Part 2, row 6).

    free -m    # "available" >= 8000 MB
    HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python hw/tilelang/build.py [variants|cubins|parts|all]

Every fencecut / ptxas / cuobjdump / nvdisasm call runs under scripts/capped.sh (6G for fencecut,
3G for the toolchain); the whole script holds one heavy.sh slot.

Stages:
  variants  `fencecut repair --mode M --entry main_kernel --verify --ptxas --sass` on the corpus PTX
            for M in relaxed (rr), strict (rs), defensive (rd), strict-unweighted (rsu). Each row
            is checked against results/place.jsonl (added sites, cost, fences, the SASS fence
            count); strict-unweighted has no rows there and is compared with strict. Identical
            PTX outputs are merged (the original included).
  cubins    every distinct PTX -> cubin with the ptxas step nvcc runs for the corpus command
            (toolchain.nvcc_ptxas_step), the FENCE.VIEW.ASYNC count against place.jsonl, and the
            SASS position check (sasspos.check with anchors) of each variant cubin against the
            original cubin.
  parts     the launch specs in run.py are checked against TileLang's host dumps (tensor-map
            arguments, parameter order, grid, block, dynamic shared memory); then the two part
            dirs build/jobs/p6_parts/tilelang_{h100,b200}/ = run.py, cudrv.py, manifest.json,
            cubin/*.cubin and part.json (sha256 of every file).
Outputs: build/p6/tilelang/<kernel>/{<mode>.ptx, <mode>.log, table.jsonl}, build/p6/tilelang/
{asm/, cubin/, sass/, variants.json, cubins.json, manifest.json}.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from fencecut import toolchain  # noqa: E402

BUILD = ROOT / "build" / "p6" / "tilelang"
PARTS = ROOT / "build" / "jobs" / "p6_parts"
CORPUS = ROOT / "corpus" / "out" / "tilelang"
META = json.loads((CORPUS / "meta.json").read_text())["files"]
CAPPED = [str(ROOT / "scripts" / "capped.sh"), "-m", "6G"]
FENCECUT = str(ROOT / ".venv" / "bin" / "fencecut")
ENTRY = "main_kernel"
MODES = {"rr": "relaxed", "rs": "strict", "rd": "defensive", "rsu": "strict-unweighted"}
KERNELS = {   # kernel: (gpu, host dump)
    "fa_fwd.sm_100a": ("b200", BUILD / "src" / "fa_fwd.sm_100a.host.txt"),
    "fa_fwd_perf.sm_100a": ("b200", BUILD / "src" / "fa_fwd_perf.sm_100a.host.txt"),
    "fa_fwd_causal.sm_100a": ("b200", BUILD / "src" / "fa_fwd_causal.sm_100a.host.txt"),
    "fa_fwd.sm_90a": ("h100", BUILD / "src" / "fa_fwd.sm_90a.host.txt"),
    "issue2634_dense.sm_90a": ("h100", ROOT / "build" / "hw_demo" / "tilelang" / "src" / "dense.host.txt"),
}
GPU_CC = {"h100": [9, 0], "b200": [10, 0]}
TIMEOUT_S = {"h100": 90, "b200": 90}


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: pathlib.Path) -> str:
    return str(pathlib.Path(p).resolve().relative_to(ROOT))


def arch_of(kernel: str) -> str:
    return kernel.split(".")[1]


# ---------------------------------------------------------------- place.jsonl

def place_rows() -> dict:
    out = {}
    for line in (ROOT / "results" / "place.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("suite") == "tilelang" and r.get("operation") == "repair":
            out[(r["file"], r["entry"], r["mode"])] = r
    return out


def summary(row: dict) -> dict:
    sass = row.get("checks", {}).get("sass", {})
    return {"added": row["added"], "cost": row["cost"], "fences": row["fences"], "lower_bound": row.get("lower_bound"),
            "exact": row.get("exact"), "fence_view_async": sass.get("fence_view_async"),
            "sass_ok": sass.get("ok"), "placed": sass.get("placed"), "missing": sass.get("missing")}


def compare_rows(got: dict, want: dict | None) -> dict:
    if want is None:
        return {"match": None, "note": "no place.jsonl row"}
    keys = ("added", "cost", "fences", "fence_view_async")
    diffs = {k: [got[k], want[k]] for k in keys if got[k] != want[k]}
    return {"match": not diffs, "diffs": diffs}


# ---------------------------------------------------------------- stage 1: variants

def stage_variants(kernels) -> dict:
    rows = place_rows()
    report = {}
    for kernel in kernels:
        src = CORPUS / f"{kernel}.ptx"
        kdir = BUILD / kernel
        kdir.mkdir(parents=True, exist_ok=True)
        table = kdir / "table.jsonl"
        table.unlink(missing_ok=True)
        original = src.read_text()
        texts = {"original": original}
        entry = {"source": rel(src), "source_sha256": sha(src), "modes": {}}
        for short, mode in MODES.items():
            out = kdir / f"{short}.ptx"
            cmd = [*CAPPED, FENCECUT, "repair", str(src), "-o", str(out), "--mode", mode, "--entry", ENTRY,
                   "--verify", "--ptxas", "--sass", "--table", str(table)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            (kdir / f"{short}.log").write_text(f"$ {' '.join(cmd)}\nrc={res.returncode}\n{res.stdout}\n{res.stderr}")
            row = json.loads(table.read_text().splitlines()[-1])
            assert row["mode"] == mode and row["entry"] == ENTRY, row
            got = summary(row)
            want_mode = "strict" if mode == "strict-unweighted" else mode
            want = rows.get((rel(src), ENTRY, want_mode))
            cmp = compare_rows(got, summary(want) if want else None)
            if mode == "strict-unweighted":
                cmp["compared_with"] = "strict"
            text = out.read_text()
            texts[short] = text
            checks = row.get("checks", {})
            entry["modes"][short] = {"mode": mode, "rc": res.returncode, "ptx": rel(out), "ptx_sha256": sha(out),
                                     **got, "vs_place": cmp,
                                     "verify_ok": all(checks.get(k, {}).get("ok", False)
                                                      for k in ("diff", "rerun", "forbidden", "ptxas", "sass")),
                                     "checks_ok": {k: v.get("ok") for k, v in checks.items() if isinstance(v, dict)}}
            print(f"{kernel:24s} {short:3s} rc={res.returncode} +{got['fences']} cost={got['cost']} "
                  f"FVA={got['fence_view_async']} sass_ok={got['sass_ok']} vs_place={cmp}")
        # deduplicate identical PTX (first name wins; the original first)
        distinct, alias = {}, {}
        for name, text in texts.items():
            same = next((d for d, t in distinct.items() if t == text), None)
            if same is None:
                distinct[name] = text
            alias[name] = same or name
        entry["alias"] = alias
        entry["distinct"] = list(distinct)
        print(f"{kernel:24s} distinct: {entry['distinct']}  alias: {alias}")
        report[kernel] = entry
    return report


# ---------------------------------------------------------------- stage 2: cubins

def fence_view_async(sass: list[str]) -> int:
    return sum("FENCE.VIEW.ASYNC" in s for s in sass)


def stage_cubins(variants: dict) -> dict:
    from fencecut import sasspos
    out = {}
    (BUILD / "cubin").mkdir(parents=True, exist_ok=True)
    (BUILD / "sass").mkdir(parents=True, exist_ok=True)
    for kernel, v in variants.items():
        argv = toolchain.nvcc_ptxas_step(META[f"{kernel}.ptx"]["cmd"])
        arch = arch_of(kernel)
        recs = {}
        ptx_of = {"original": ROOT / v["source"]} | {s: ROOT / v["modes"][s]["ptx"] for s in v["distinct"] if s != "original"}
        for name, ptx in ptx_of.items():
            res = toolchain.assemble(ptx.read_text(), arch, BUILD / "asm" / kernel, argv=argv, name=name)
            if not res.ok:
                raise SystemExit(f"{kernel} {name}: ptxas failed\n{res.stderr[-2000:]}")
            cubin = BUILD / "cubin" / f"{kernel}.{name}.cubin"
            shutil.copy2(res.cubin, cubin)
            sass = toolchain.sass_functions(cubin)[ENTRY]
            (BUILD / "sass" / f"{kernel}.{name}.sass").write_text("\n".join(sass) + "\n")
            fva = fence_view_async(sass)
            if name == "original":
                expect = v["modes"]["rr"]["fence_view_async"][0]
            else:
                expect = v["modes"][name]["fence_view_async"][1]
            rec = {"ptx": rel(ptx), "ptx_sha256": sha(ptx), "cubin": rel(cubin), "cubin_sha256": sha(cubin),
                   "cubin_bytes": cubin.stat().st_size, "ptxas": argv, "registers": res.registers.get(ENTRY),
                   "spills": res.spills.get(ENTRY), "sass_insns": len(sass), "fence_view_async": fva,
                   "expected_fence_view_async": expect, "fva_match": fva == expect,
                   "modes": [m for m, a in v["alias"].items() if a == name]}
            if name != "original":
                an = sasspos.anchors(ptx_of["original"].read_text(), ptx.read_text(), names={ENTRY})
                sp = sasspos.check(BUILD / "cubin" / f"{kernel}.original.cubin", cubin,
                                   inserted={ENTRY: v["modes"][name]["fences"]}, anchors=an)
                pf = sp.per_function.get(ENTRY, {})
                anchors = pf.get("anchors", [])
                rec["sasspos"] = {"ok": sp.ok, "problems": sp.problems[:20], "inserted": pf.get("inserted"),
                                  "placed": sum(1 for a in anchors if a.get("status") == "placed"),
                                  "anchors": len(anchors),
                                  "not_placed": [a for a in anchors if a.get("status") != "placed"][:10],
                                  "chains": [c.get("status") for c in pf.get("chains", [])]}
            recs[name] = rec
            sp_txt = "" if name == "original" else f" sasspos ok={rec['sasspos']['ok']} placed={rec['sasspos']['placed']}/{rec['sasspos']['anchors']}"
            print(f"{kernel:24s} {name:8s} FVA={fva} (expect {expect}) regs={rec['registers']} "
                  f"{rec['cubin_bytes']} B{sp_txt}")
        out[kernel] = recs
    return out


# ---------------------------------------------------------------- stage 3: parts

TMAP_RE = re.compile(r'T\.call_packed\("__tvm_tensormap_create_tiled", (\w+), (.*)\)')
LAUNCH_RE = re.compile(r'T\.call_packed\("main_kernel", (.*)\)')


def parse_host(text: str) -> dict:
    """Tensor-map encode arguments and the launch from TileLang's host module text.
    __tvm_tensormap_create_tiled(desc, dtype, rank, tensor, dims[rank], strides[rank] (element size
    first), box[rank], element strides[rank], interleave, swizzle, l2 promotion, oob fill);
    main_kernel(params..., grid dims (one per T.Kernel axis), block x y z, dynamic smem); the grid
    is padded to 3 dims with 1s."""
    tmaps = {}
    for m in TMAP_RE.finditer(text):
        desc, rest = m.group(1), [a.strip() for a in m.group(2).split(",")]
        dtype, rank, tensor = int(rest[0]), int(rest[1]), rest[2]
        nums = [int(x) for x in rest[3:]]
        dims, strides, box, estr = (nums[i * rank:(i + 1) * rank] for i in range(4))
        interleave, swizzle, l2, oob = nums[4 * rank:4 * rank + 4]
        tmaps[desc] = {"dtype": dtype, "tensor": tensor, "dims": dims, "elem_bytes": strides[0],
                       "strides": strides[1:], "box": box, "elem_strides": estr, "interleave": interleave,
                       "swizzle": swizzle, "l2": l2, "oob": oob}
    launches = LAUNCH_RE.findall(text)
    assert len(launches) == 1, launches
    args = [a.strip() for a in launches[0].split(",")]
    n_num = next(i for i in range(len(args), 0, -1) if not args[i - 1].lstrip("-").isdigit())
    params, nums = args[:n_num], [int(x) for x in args[n_num:]]
    assert 5 <= len(nums) <= 7, nums
    grid = nums[:-4] + [1] * (7 - len(nums))
    return {"tmaps": tmaps, "params": params, "grid": grid, "block": nums[-4:-1], "dynamic_smem": nums[-1]}


def spec_vs_host(spec: dict, host: dict) -> list[str]:
    """Differences between a run.py launch spec and the host dump (empty = consistent)."""
    bad = []
    if spec["params"] != host["params"]:
        bad.append(f"params {spec['params']} != {host['params']}")
    if list(spec["grid"]) != host["grid"]:
        bad.append(f"grid {spec['grid']} != {host['grid']}")
    if [spec["block"], 1, 1] != host["block"]:
        bad.append(f"block {spec['block']} != {host['block']}")
    if spec["smem"] != host["dynamic_smem"]:
        bad.append(f"smem {spec['smem']} != {host['dynamic_smem']}")
    if set(spec["tmaps"]) != set(host["tmaps"]):
        bad.append(f"tensor maps {sorted(spec['tmaps'])} != {sorted(host['tmaps'])}")
    for name, (tensor, dims, strides, box, swizzle) in spec["tmaps"].items():
        h = host["tmaps"].get(name)
        if h is None:
            continue
        mine = {"tensor": tensor, "dims": list(dims), "strides": list(strides), "box": list(box), "swizzle": swizzle,
                "dtype": 6, "elem_bytes": 2, "elem_strides": [1] * len(dims), "interleave": 0, "l2": 2, "oob": 0}
        for k, val in mine.items():
            if h[k] != val:
                bad.append(f"{name}.{k}: {val} != host {h[k]}")
    return bad


def stage_parts(kernels, variants: dict, cubins: dict) -> dict:
    import run as runmod
    problems = []
    for kernel in kernels:
        host = parse_host(KERNELS[kernel][1].read_text())
        bad = spec_vs_host(runmod.SPECS[kernel], host)
        problems += [f"{kernel}: {b}" for b in bad]
        print(f"{kernel:24s} spec vs host dump: {'ok' if not bad else bad}")
        for name, rec in cubins[kernel].items():
            if not rec["fva_match"]:
                problems.append(f"{kernel} {name}: FENCE.VIEW.ASYNC {rec['fence_view_async']} != {rec['expected_fence_view_async']}")
            if name != "original" and not rec["sasspos"]["ok"]:
                problems.append(f"{kernel} {name}: SASS position check failed: {rec['sasspos']['problems'][:3]}")
        for short, m in variants[kernel]["modes"].items():
            if m["rc"] != 0 or not m["verify_ok"]:
                problems.append(f"{kernel} {short}: fencecut rc={m['rc']} checks {m['checks_ok']}")
            if short != "rsu" and m["vs_place"]["match"] is False:
                problems.append(f"{kernel} {short}: differs from place.jsonl {m['vs_place']['diffs']}")
    if problems:
        print("REFUSING to package:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    manifest = {"note": "P6 TileLang part: fencecut repair variants of TileLang kernels, bitwise against the original",
                "kernels": {}}
    for kernel in kernels:
        v = variants[kernel]
        manifest["kernels"][kernel] = {
            "gpu": KERNELS[kernel][0], "cc": GPU_CC[KERNELS[kernel][0]], "source_ptx": v["source"],
            "source_ptx_sha256": v["source_sha256"], "host_dump": rel(KERNELS[kernel][1]),
            "alias": v["alias"],
            "variants": {name: {k: rec[k] for k in ("cubin_sha256", "cubin_bytes", "fence_view_async", "registers",
                                                   "spills", "modes", "ptx_sha256")}
                         | {"cubin": f"cubin/{kernel}.{name}.cubin",
                            "fences_added": 0 if name == "original" else v["modes"][name]["fences"],
                            "cost": 0 if name == "original" else v["modes"][name]["cost"]}
                         for name, rec in cubins[kernel].items()}}
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    sizes = {}
    for gpu in ("h100", "b200"):
        mine = [k for k in kernels if KERNELS[k][0] == gpu]
        if not mine:
            continue
        part = PARTS / f"tilelang_{gpu}"
        if part.exists():
            shutil.rmtree(part)
        (part / "cubin").mkdir(parents=True)
        shutil.copy2(HERE / "run.py", part / "run.py")
        shutil.copy2(HERE / "cudrv.py", part / "cudrv.py")
        man = {"gpu": gpu, "cc": GPU_CC[gpu], **{k: manifest[k] for k in ("note",)},
               "kernels": {k: manifest["kernels"][k] for k in mine}}
        (part / "manifest.json").write_text(json.dumps(man, indent=1))
        for k in mine:
            for name in cubins[k]:
                shutil.copy2(BUILD / "cubin" / f"{k}.{name}.cubin", part / "cubin" / f"{k}.{name}.cubin")
        files = {rel_(p, part): sha(p) for p in sorted(part.rglob("*")) if p.is_file() and p.name != "part.json"}
        (part / "part.json").write_text(json.dumps({"name": "tilelang", "gpu": gpu, "timeout_s": TIMEOUT_S[gpu],
                                                    "files": files}, indent=1))
        size = sum(p.stat().st_size for p in part.rglob("*") if p.is_file())
        sizes[gpu] = size
        print(f"part {rel(part)}: {len(files)} files, {size} bytes, kernels {mine}")
    return sizes


def rel_(p: pathlib.Path, base: pathlib.Path) -> str:
    return str(p.relative_to(base))


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    kernels = [k for k in (sys.argv[2].split(",") if len(sys.argv) > 2 else KERNELS)]
    BUILD.mkdir(parents=True, exist_ok=True)
    vpath, cpath = BUILD / "variants.json", BUILD / "cubins.json"
    if stage in ("variants", "all"):
        variants = stage_variants(kernels)
        old = json.loads(vpath.read_text()) if vpath.exists() else {}
        vpath.write_text(json.dumps(old | variants, indent=1))
    variants = json.loads(vpath.read_text())
    if stage in ("cubins", "all"):
        cubins = stage_cubins({k: variants[k] for k in kernels})
        old = json.loads(cpath.read_text()) if cpath.exists() else {}
        cpath.write_text(json.dumps(old | cubins, indent=1))
    if stage in ("parts", "all"):
        cubins = json.loads(cpath.read_text())
        stage_parts(kernels, variants, cubins)
    return 0


if __name__ == "__main__":
    sys.exit(main())
