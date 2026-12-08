#!/usr/bin/env python3
"""P7 follow-up bundles (results/p7-prereg.md, Deviation 5): large-tile shapes and Triton at-fences.
Builds and gates locally; never submits. Heavy steps (ptxas on Triton PTX, fencecut instrument)
run under scripts/capped.sh; run the whole command through scripts/heavy.sh (one slot).

    HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python -m hw.p7.followup atf     # Triton at-fences builds
    .venv/bin/python -m hw.p7.followup maps                                         # results/p7-fu/**/MAP.json
    HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python -m hw.p7.followup parts   # the three parts (+ --dry)
    .venv/bin/python -m hw.p7.followup bundle                                       # build/jobs/p7fu_{h100,b200}
    HEAVY_LOCK_DIR=... scripts/heavy.sh .venv/bin/python -m hw.p7.followup all

Contents (Deviation 5):
  H100, gemm_fu_h100: coop_c1's round-1 profiling copy (binary `prof`) and its round-2 at-fences builds
      atf_rr_prof (profiled 10f57049c092) and atf_rr_static (static 371a16e7687f), each at 8192x4096x64
      and 8192x8192x256, after the uninstrumented original (d_hash equal, counters zero); 2 launches
      each (determinism);
  H100, triton_fu_h100: matmul_persistent_subtile.sm_90a, at-fences build of d3a19a626f01 at the 3
      round-1 shapes;
  B200, triton_fu_b200: matmul_persistent_ws.sm_100a, round 1's profiling copy at 8192x8192x512 and
      at-fences builds of d6353dc917d6 (static repair/relaxed) and d5d35dfd492e (profiled union) at the
      3 round-1 shapes and 8192x8192x512; attn_fwd_ws.sm_100a, at-fences build of 5523c51dc6ec at its
      3 round-1 shapes.
Every profile goes to OUT/p7-fu/<suite>/<name>.<arch>.<build>/<gpu>.<shape>.json; maps (new ones and
byte-identical copies of the round-1/2 maps used) to results/p7-fu/<suite>/<name>.<arch>.<build>/MAP.json.
Nothing is written under results/p7-profiles/ or results/p7-atf/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

F = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F))

FU = F / "build/p7/fu"
RESULTS = F / "results/p7-fu"
FORBIDDEN = (F / "results/p7-profiles", F / "results/p7-atf")
PROFILE_ROOT = "p7-fu"

GEMM_KEY = "cutlass/gemm_sm90_coop_c1.sm_90a"
GEMM_SHAPES = ["8192x4096x64", "8192x8192x256"]
# the coop_c1 builds of round 1 and 2 (build/hw_p7prof/coop_c1, p7_verify.json): build -> (map, placed output)
GEMM_BUILDS = {
    "prof": ("results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/MAP.json", None),
    "atf_rr_prof": ("results/p7-atf/cutlass/gemm_sm90_coop_c1.sm_90a.atf_rr_prof/MAP.json", "10f57049c092"),
    "atf_rr_static": ("results/p7-atf/cutlass/gemm_sm90_coop_c1.sm_90a.atf_rr_static/MAP.json", "371a16e7687f"),
}
BIG_MATMUL = {"name": "8192x8192x512", "args": {"M": 8192, "N": 8192, "K": 512}}
ROUND1 = {"matmul": ["2048x2048x2048", "4096x4096x512", "1000x1992x1048"],
          "attention": ["1x8x1024", "2x16x2048", "3x5x384"]}
# Triton at-fences builds: key -> [placed output sha prefix]
TRITON_ATF = {
    "triton/matmul_persistent_subtile.sm_90a": ["d3a19a626f01"],
    "triton/matmul_persistent_ws.sm_100a": ["d6353dc917d6", "d5d35dfd492e"],
    "triton/attn_fwd_ws.sm_100a": ["5523c51dc6ec"],
}
# round 1's matmul_ws profiling build (build/jobs/p7r1_b200/triton_b200/manifest.json)
WS_PROF = {"ptx": "build/p7/inst/triton/matmul_persistent_ws.sm_100a.ptx",
           "map": "results/p7-profiles/triton/matmul_persistent_ws.sm_100a/MAP.json",
           "cubin_sha256": "193d30345eafca06330d7f77586fff5fd7f775d1eec55f758ad0dc921cebd30e"}
PARTS = {"h100": ["gemm_fu_h100", "triton_fu_h100"], "b200": ["triton_fu_b200"]}
TIMEOUTS = {"gemm_fu_h100": 130, "triton_fu_h100": 60, "triton_fu_b200": 90}
BUNDLES = {"h100": "p7fu_h100", "b200": "p7fu_b200"}


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    return str(pathlib.Path(p).resolve().relative_to(F))


def safe_dest(p: pathlib.Path) -> pathlib.Path:
    p = p.resolve()
    if any(p.is_relative_to(x) for x in FORBIDDEN):
        raise SystemExit(f"refused: {p} is under a round-1/2 results directory")
    return p


def candidate(key: str, prefix: str) -> dict:
    from hw.p7 import round2
    return round2.candidate(key, prefix)


def atf_name(prefix: str) -> str:
    return f"atf_{prefix}"


def result_dir(key: str, build: str) -> pathlib.Path:
    suite, name = key.split("/")
    return RESULTS / suite / f"{name}.{build}"


def load_index() -> dict:
    p = FU / "index.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_index(idx: dict) -> None:
    FU.mkdir(parents=True, exist_ok=True)
    (FU / "index.json").write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")


def copy_map(src: pathlib.Path, key: str, build: str) -> pathlib.Path:
    dst = safe_dest(result_dir(key, build) / "MAP.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        raise SystemExit(f"refused: {rel(dst)} exists with other bytes")
    shutil.copyfile(src, dst)
    return dst


# ---------------------------------------------------------------------------------- stages

def stage_atf() -> dict:
    """Triton at-fences builds (hw/p7/round2.at_fences: instrument --at-fences, re-parse, statement
    diff = counters only, ptxas with Triton's own argv) -> build/p7/fu/atf/<key>/atf_<sha12>.{ptx,MAP.json}."""
    from hw.p7 import round2
    idx = load_index()
    for key, prefixes in TRITON_ATF.items():
        for prefix in prefixes:
            c = candidate(key, prefix)
            name = atf_name(prefix)
            row = round2.at_fences(key, F / c["ptx"], name, False, c["ptx"], out_dir=FU)
            row.update(placed_sha256=c["sha256"], labels=c["labels"])
            idx.setdefault(key, {})[name] = row
            print(json.dumps({k: row[k] for k in ("ptx", "map_sha256", "counters", "gates", "registers", "spills")}))
            for f in row["fences"]:
                print(f"  counter {f['i']}: line {f['line']}: {f['text']}")
    save_index(idx)
    return idx


def stage_maps() -> dict:
    """Every map the follow-up uses, under results/p7-fu (new at-fences maps; byte-identical copies
    of the round-1/2 maps) -> build/p7/fu/maps.json {key/build: {map, sha256, from}}."""
    idx = load_index()
    out = {}
    for build, (mp, _) in GEMM_BUILDS.items():
        dst = copy_map(F / mp, GEMM_KEY, build)
        out[f"{GEMM_KEY}/{build}"] = {"map": rel(dst), "sha256": sha(dst), "from": mp}
    key = "triton/matmul_persistent_ws.sm_100a"
    dst = copy_map(F / WS_PROF["map"], key, "prof")
    out[f"{key}/prof"] = {"map": rel(dst), "sha256": sha(dst), "from": WS_PROF["map"]}
    for key, prefixes in TRITON_ATF.items():
        for prefix in prefixes:
            row = idx.get(key, {}).get(atf_name(prefix))
            if row is None:
                raise SystemExit(f"{key} {prefix}: run the atf stage first")
            if sha(F / row["map"]) != row["map_sha256"]:
                raise SystemExit(f"{row['map']} changed since the atf stage")
            dst = copy_map(F / row["map"], key, atf_name(prefix))
            out[f"{key}/{atf_name(prefix)}"] = {"map": rel(dst), "sha256": sha(dst), "from": row["map"],
                                                "placed_sha256": row["placed_sha256"], "input": row["input"]}
    FU.mkdir(parents=True, exist_ok=True)
    (FU / "maps.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for k, v in out.items():
        print(f"{v['sha256'][:12]}  {v['map']}")
    return out


def triton_specs() -> dict:
    """The two Triton part specs for hw/triton/build.py build_instrumented_part."""
    idx = load_index()
    maps = json.loads((FU / "maps.json").read_text())

    def atf(key: str, prefix: str, shapes: list[str]) -> dict:
        row = idx[key][atf_name(prefix)]
        m = maps[f"{key}/{atf_name(prefix)}"]
        return {"ptx": row["ptx"], "map": m["map"], "source": row["input"], "kind": "at_fences",
                "name_arch": f"{key.split('/')[1]}.{atf_name(prefix)}", "shapes": shapes}
    sub, ws, attn = "triton/matmul_persistent_subtile.sm_90a", "triton/matmul_persistent_ws.sm_100a", "triton/attn_fwd_ws.sm_100a"
    big = BIG_MATMUL["name"]
    return {
        "h100": {"name": "triton_fu_h100", "gpu": "h100", "profile_root": PROFILE_ROOT,
                 "note": "P7 follow-up (Deviation 5): Triton at-fences, subtile sm_90a static optimize d3a19a626f01",
                 "kernels": {sub.split("/")[1]: {"instrumented": {
                     atf_name("d3a19a626f01"): atf(sub, "d3a19a626f01", ROUND1["matmul"])}}}},
        "b200": {"name": "triton_fu_b200", "gpu": "b200", "profile_root": PROFILE_ROOT,
                 "note": "P7 follow-up (Deviation 5): matmul_ws profiling copy at 8192x8192x512, at-fences of "
                         "d6353dc917d6 / d5d35dfd492e (round-1 shapes + 8192x8192x512) and attn_ws 5523c51dc6ec",
                 "kernels": {
                     ws.split("/")[1]: {"extra_shapes": [BIG_MATMUL], "instrumented": {
                         "prof": {"ptx": WS_PROF["ptx"], "map": maps[f"{ws}/prof"]["map"],
                                  "source": f"corpus/out/{ws}.ptx", "kind": "profile",
                                  "name_arch": f"{ws.split('/')[1]}.prof", "shapes": [big],
                                  "expect_cubin_sha256": WS_PROF["cubin_sha256"]},
                         atf_name("d6353dc917d6"): atf(ws, "d6353dc917d6", ROUND1["matmul"] + [big]),
                         atf_name("d5d35dfd492e"): atf(ws, "d5d35dfd492e", ROUND1["matmul"] + [big])}},
                     attn.split("/")[1]: {"instrumented": {
                         atf_name("5523c51dc6ec"): atf(attn, "5523c51dc6ec", ROUND1["attention"])}}}},
    }


def gemm_namespace() -> argparse.Namespace:
    from hw.p7 import build as b7
    maps = json.loads((FU / "maps.json").read_text())
    return argparse.Namespace(
        gpu="h100", name="gemm_fu_h100", configs=["coop_c1"], bitexact=None, seeds=[1, 2, 3],
        at_fences=[f"coop_c1:{v}={F / maps[f'{GEMM_KEY}/{v}']['map']}" for v in ("atf_rr_prof", "atf_rr_static")],
        timeout=TIMEOUTS["gemm_fu_h100"], with_prof=True, prof_label="prof", shapes=GEMM_SHAPES,
        profile_root=PROFILE_ROOT, inst_root=b7.INST_ROOT, map_root=b7.MAP_ROOT)


def stage_parts(which: list[str] | None = None) -> dict:
    from hw.p7 import build as b7
    sys.path.insert(0, str(F / "hw/triton"))
    import build as tb   # hw/triton/build.py
    out = {}
    which = which or ["gemm_fu_h100", "triton_fu_h100", "triton_fu_b200"]
    if "gemm_fu_h100" in which:
        out["gemm_fu_h100"] = b7.build_gemm(gemm_namespace())
        check_gemm_part(b7.PARTS / "gemm_fu_h100")
    specs = triton_specs()
    for gpu in ("h100", "b200"):
        name = specs[gpu]["name"]
        if name in which:
            part = tb.build_instrumented_part(specs[gpu], timeout_s=TIMEOUTS[name])
            out[name] = tb.stage_dry(part)["estimate"]
            check_triton_part(part)
    return out


def check_gemm_part(d: pathlib.Path) -> None:
    """The GEMM part's plan: the three builds, the follow-up shapes, the p7-fu root, each map equal to
    the one verified with the build, the worker shipped unchanged."""
    from hw.ptxswap import core
    plan = json.loads((d / "plan.json").read_text())
    assert plan["profile_root"] == PROFILE_ROOT, plan.get("profile_root")
    assert plan["profile_shapes"] == [[int(x) for x in s.split("x")] + [2] for s in GEMM_SHAPES]
    assert [p["variant"] for p in plan["profiles"]] == ["prof", "atf_rr_prof", "atf_rr_static"]
    assert not plan["gemms"]
    ver = json.loads((F / "build/hw_p7prof/coop_c1/p7_verify.json").read_text())
    for p in plan["profiles"]:
        assert p["map_sha256"] == sha(F / GEMM_BUILDS[p["variant"]][0]) == ver["variants"][p["variant"]]["map"]["sha256"]
        assert p["name_arch"] == f"gemm_sm90_coop_c1.sm_90a.{p['variant']}"
    r1 = json.loads((F / "build/jobs/p7r1_h100/gemm_prof_h100/plan.json").read_text())["binaries"]
    r2 = json.loads((F / "build/jobs/p7r2_h100/gemm_r2_h100/plan.json").read_text())["binaries"]
    for arc, h in plan["binaries"].items():     # the same binaries as round 1 (prof, original) and 2 (atf)
        assert h == r1.get(arc, r2.get(arc)), arc
    assert core.sha256(d / "worker.py") == core.sha256(F / "hw/ptxswap/worker.py")
    print(f"[followup] {rel(d)}: plan ok (binaries = round 1/2's, maps = verified, root {PROFILE_ROOT})")


def check_triton_part(d: pathlib.Path) -> None:
    man = json.loads((d / "manifest.json").read_text())
    assert man["profile_root"] == PROFILE_ROOT
    for k, e in man["kernels"].items():
        for lab, x in e["instrumented"].items():
            assert x["require_bitwise"] and x["name_arch"] == f"{k}.{lab}", (k, lab)
            assert sha(d / x["map"]) == x["map_sha256"]
    print(f"[followup] {rel(d)}: manifest ok")


def stage_bundle() -> dict:
    from hw import assemble_bundle as ab
    from hw.p7 import build as b7
    ab.PARTS = b7.PARTS
    for d in [b7.PARTS / p for ps in PARTS.values() for p in ps]:
        for pc in list(d.rglob("__pycache__")):
            shutil.rmtree(pc)
    out = {}
    for gpu, parts in PARTS.items():
        rc = ab.main(["--gpu", gpu, "--name", BUNDLES[gpu], "--parts", *parts,
                      "--note", f"P7 follow-up, Deviation 5 ({gpu})"])
        if rc:
            raise SystemExit(f"bundle {gpu} failed")
        bundle = F / "build/jobs" / BUNDLES[gpu]
        for pc in list(bundle.rglob("__pycache__")):
            shutil.rmtree(pc)
        out[gpu] = json.loads((F / f"build/jobs/{BUNDLES[gpu]}.manifest.json").read_text())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("atf", "maps", "parts", "bundle", "all"))
    ap.add_argument("--parts", nargs="+", help="parts: only these")
    args = ap.parse_args(argv)
    if args.stage in ("atf", "all"):
        stage_atf()
    if args.stage in ("maps", "all"):
        stage_maps()
    if args.stage in ("parts", "all"):
        stage_parts(args.parts)
    if args.stage in ("bundle", "all"):
        stage_bundle()
    return 0


if __name__ == "__main__":
    sys.exit(main())
