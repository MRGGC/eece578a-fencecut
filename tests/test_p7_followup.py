"""P7 follow-up (results/p7-prereg.md, Deviation 5): the p7-fu profile root, the GEMM wrapper around
the unchanged worker, the Triton harness's instrumented builds, the report's pieces, and the built
bundles (skipped when build/ does not hold them)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tests"))

import p7_fu_report as R  # noqa: E402
import test_triton_launcher as T  # noqa: E402

COOP = "cutlass/gemm_sm90_coop_c1.sm_90a"


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- profjson root

def test_profjson_root(monkeypatch):
    pj = T._load("p7_profjson_fu", ROOT / "hw/p7/profjson.py")
    assert pj.rel_path("cutlass", "x.sm_90a", "h100", "8x8x8") == "p7-profiles/cutlass/x.sm_90a/h100.8x8x8.json"
    monkeypatch.setattr(pj, "ROOT", "p7-fu")
    assert pj.rel_path("cutlass", "x.sm_90a.prof", "h100", "8x8x8") == "p7-fu/cutlass/x.sm_90a.prof/h100.8x8x8.json"
    monkeypatch.setattr(pj, "ROOT", "../p7-profiles")
    with pytest.raises(ValueError):
        pj.rel_path("cutlass", "x", "h100", "8x8x8")


# ---------------------------------------------------------------- GEMM wrapper + unchanged worker (fake binaries)

FAKE_GEMM = r'''#!/usr/bin/env python3
import json, os, sys
m, n, k, iters, seed = (int(x) for x in sys.argv[1:6])
counts = [0] * 4096
if INSTRUMENTED:
    counts[:3] = [7 * seed, m // 128, n // 128]
p = os.environ.get("FENCECUT_PROF_OUT")
if p:
    with open(p, "w") as f:
        json.dump({"version": 1, "shape": {"name": f"{m}x{n}x{k}", "args": {"m": m, "n": n, "k": k}},
                   "tiles": (m // 128) * (n // 128), "launches": iters + 1, "counts": counts, "varying": [],
                   "check": {"ok": True, "d_hash": "00ab"}}, f)
print(json.dumps({"ok": True, "mismatches": 0, "iter_mismatches_total": 0, "iter_hash_differs": 0,
                  "d_hash": "00ab", "prof_launches": iters + 1}))
'''


def _fake_gemm_part(tmp: pathlib.Path) -> pathlib.Path:
    from hw.ptxswap import core, part as p6part
    d = tmp / "gemm_fu_fake"
    (d / "maps/x.sm_90a.prof").mkdir(parents=True)
    bins = tmp / "bins"
    bins.mkdir()
    for v, inst in (("original", False), ("prof", True)):
        (bins / v).write_text(FAKE_GEMM.replace("INSTRUMENTED", str(inst)))
    mp = d / "maps/x.sm_90a.prof/MAP.json"
    mp.write_text(json.dumps({"version": 1, "file": "x.ptx", "sha256": "0" * 64, "symbol": "__fencecut_prof",
                              "declared": "reused", "capacity": 4096,
                              "counters": [{"i": i, "entry": "k", "key": ["block", i]} for i in range(3)]}))
    files = {"bin/c1__original": bins / "original", "bin/c1__prof": bins / "prof"}
    (d / "bins.tar.xz").write_bytes(p6part.xz_tar(files))
    plan = {"name": "gemm_fu_fake", "gpu": "h100", "archive": "bins.tar.xz", "gemm_timeout_s": 20,
            "profile_shapes": [[256, 512, 64, 2], [512, 512, 64, 2]], "profile_seed": 1, "profile_root": "p7-fu",
            "profiles": [{"config": "c1", "variant": "prof", "compare_with": "original",
                          "map": "maps/x.sm_90a.prof/MAP.json", "map_sha256": sha(mp), "file": "x.ptx",
                          "arch": "sm_90a", "suite": "cutlass", "name_arch": "x.sm_90a.prof"}],
            "gemms": [], "examples": [], "budget_s": 60,
            "binaries": {a: core.sha256(p) for a, p in files.items()}}
    (d / "plan.json").write_text(json.dumps(plan))
    shutil.copy2(ROOT / "hw/p7/fu_gemm_run.py", d / "run.py")
    shutil.copy2(ROOT / "hw/ptxswap/worker.py", d / "worker.py")
    shutil.copy2(ROOT / "hw/p7/profjson.py", d / "profjson.py")
    return d


def test_gemm_wrapper_writes_under_p7_fu(tmp_path):
    d = _fake_gemm_part(tmp_path)
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    dry = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=d, capture_output=True, text=True,
                         env=env, timeout=120)
    assert dry.returncode == 0, dry.stderr
    assert json.loads((out / "gemm_fu_fake.dry.json").read_text())["ok"]
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True, env=env,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads((out / "gemm_fu_fake.json").read_text())
    assert res["profiles"] == ["p7-fu/cutlass/x.sm_90a.prof/h100.256x512x64.json",
                               "p7-fu/cutlass/x.sm_90a.prof/h100.512x512x64.json"]
    assert all(c["pass"] and c["reference_counts_zero"] and c["bitwise_equal_original"] for c in res["cases"])
    assert not (out / "p7-profiles").exists()
    prof = json.loads((out / res["profiles"][1]).read_text())
    assert prof["counts"][:3] == [7, 4, 4] and prof["map_sha256"] == sha(d / "maps/x.sm_90a.prof/MAP.json")
    assert prof["arch"] == "sm_90a" and prof["file"] == "x.ptx"


# ---------------------------------------------------------------- Triton: instrumented builds

def _inst_part(tmp: pathlib.Path) -> pathlib.Path:
    """The fake round-1/2 part with the profile and variants removed and three instrumented builds:
    'prof' (one shape), 'atf_good' (both shapes) and 'atf_bad' (corrupts one output element)."""
    part = T._fake_part(tmp)
    man = json.loads((part / "manifest.json").read_text())
    k = "matmul_persistent.sm_90a"
    e = man["kernels"][k]
    blob = (part / "cubin" / "original.cubin").read_bytes()
    e["variants"] = {"original": e["variants"]["original"]}
    e["profile"] = None
    e["instrumented"] = {}
    for lab, shapes in (("prof", ["200x264x72"]), ("atf_good", ["128x256x64", "200x264x72"]),
                        ("atf_bad", ["128x256x64"])):
        (part / "cubin" / f"{lab}.cubin").write_bytes(blob + lab.encode())
        e["instrumented"][lab] = {"cubin": f"cubin/{lab}.cubin", "sha256": sha(part / "cubin" / f"{lab}.cubin"),
                                  "map": "maps/MAP.json", "map_sha256": sha(part / "maps/MAP.json"),
                                  "kind": "profile" if lab == "prof" else "at_fences",
                                  "name_arch": f"{k}.{lab}", "shapes": shapes, "require_bitwise": True}
    for v in ("same", "bad", "profile"):
        (part / "cubin" / f"{v}.cubin").unlink()
    man["profile_root"] = "p7-fu"
    (part / "manifest.json").write_text(json.dumps(man))
    files = {str(p.relative_to(part)): sha(p) for p in sorted(part.rglob("*")) if p.is_file() and p.name != "part.json"}
    (part / "part.json").write_text(json.dumps({"name": "triton_fake", "gpu": "h100", "timeout_s": 60, "files": files}))
    return part


class MultiDev(T.FakeDev):
    """FakeDev with a counter array in every cubin whose sha256 is in `inst`."""

    def __init__(self, *a):
        super().__init__(*a)
        self.inst = set()

    def load_module(self, blob):
        mod = super().load_module(blob)
        if hashlib.sha256(blob).hexdigest() in self.inst:
            mod["globals"]["__fencecut_prof"] = (self.alloc(8 * 6), 8 * 6)
        return mod


def _run_fake(part, tmp_path, monkeypatch, name):
    run = T._load(name, part / "run.py")
    fake = MultiDev()
    s = lambda v: sha(part / "cubin" / f"{v}.cubin")
    fake.inst = {s("prof"), s("atf_good"), s("atf_bad")}
    fake.bad_sha = s("atf_bad")
    monkeypatch.setattr(run.trdrv, "Device", lambda *_: fake)

    def encode(addr, a):
        tm = run.trdrv.aligned(run.trdrv.TensorMap, 64)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.trdrv, "encode_tiled", encode)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(out)])
    assert run.main() == 0
    return out, json.loads((out / "triton_fake.json").read_text())


def test_triton_instrumented_builds(tmp_path, monkeypatch):
    part = _inst_part(tmp_path)
    out, res = _run_fake(part, tmp_path, monkeypatch, "p7_triton_run_fu1")
    k = res["kernels"]["matmul_persistent.sm_90a"]
    assert k["originals"]["ok"] and "profile" not in k and "bitexact" not in k
    inst = k["instrumented"]
    assert set(inst) == {"prof", "atf_good", "atf_bad"}
    assert list(inst["prof"]["shapes"]) == ["200x264x72"] and inst["prof"]["ok"]
    assert list(inst["atf_good"]["shapes"]) == ["128x256x64", "200x264x72"] and inst["atf_good"]["ok"]
    # the corrupting build passes no gate: reference and bitwise both fail; its profile is REJECTED
    assert not inst["atf_bad"]["ok"] and not res["ok"] and not k["ok"]
    from fencecut import profkeys
    base = out / "p7-fu" / "triton"
    for lab, shape, tiles in (("prof", "200x264x72", 4), ("atf_good", "128x256x64", 1), ("atf_good", "200x264x72", 4)):
        pf = base / f"matmul_persistent.sm_90a.{lab}" / f"h100.{shape}.json"
        prof = json.loads(pf.read_text())
        assert prof["counts"] == [tiles * (i + 1) for i in range(6)] and prof["launches"] == 3
        assert prof["check"]["ok"] and prof["check"]["require_bitwise"] and prof["check"]["bitwise_vs_original"]
        assert prof["check"]["build"] == lab
        profkeys.Profile.load(pf, map_path=part / "maps" / "MAP.json")
    assert (base / "matmul_persistent.sm_90a.atf_bad" / "h100.128x256x64.REJECTED.json").exists()
    assert not (out / "p7_profiles").exists()
    assert res["summary"]["matmul_persistent.sm_90a"]["instrumented"] == {"prof": True, "atf_good": True,
                                                                          "atf_bad": False}


def test_triton_instrumented_all_good(tmp_path, monkeypatch):
    part = _inst_part(tmp_path)
    man = json.loads((part / "manifest.json").read_text())
    del man["kernels"]["matmul_persistent.sm_90a"]["instrumented"]["atf_bad"]
    (part / "manifest.json").write_text(json.dumps(man))
    pj = json.loads((part / "part.json").read_text())
    pj["files"]["manifest.json"] = sha(part / "manifest.json")
    (part / "part.json").write_text(json.dumps(pj))
    _, res = _run_fake(part, tmp_path, monkeypatch, "p7_triton_run_fu2")
    assert res["ok"] and res["kernels"]["matmul_persistent.sm_90a"]["ok"]


def test_profile_json_require_bitwise():
    run = T._load("p7_triton_run_fu3", ROOT / "hw/triton/run.py")
    mp = json.dumps({"file": "f", "capacity": 2, "counters": []}).encode()
    info = {"name": "g", "uuid": "u"}
    shape = {"name": "s", "args": {}}
    L = [{"seed": 1, "counts": [1, 2], "ok": True, "bitwise_vs_original": True},
         {"seed": 1, "counts": [1, 2], "ok": True, "bitwise_vs_original": False}]
    assert run.profile_json(mp, "x.sm_90a", "h100", info, shape, 1, L)[1]["check"]["ok"]
    name, prof = run.profile_json(mp, "x.sm_90a", "h100", info, shape, 1, L, require_bitwise=True)
    assert not prof["check"]["ok"] and name.endswith(".REJECTED.json")


def test_triton_instrumented_spec_checked(tmp_path):
    run = T._load("p7_triton_run_fu4", ROOT / "hw/triton/run.py")
    part = _inst_part(tmp_path)
    man = json.loads((part / "manifest.json").read_text())
    e = man["kernels"]["matmul_persistent.sm_90a"]
    run.HERE = str(part)
    e["instrumented"]["prof"]["shapes"] = ["9x9x9"]
    with pytest.raises(ValueError, match="outside"):
        run.Kernel(None, "matmul_persistent.sm_90a", e, True)
    e["instrumented"]["prof"]["shapes"] = ["200x264x72"]
    e["instrumented"]["original"] = e["instrumented"]["prof"]
    with pytest.raises(ValueError, match="name of a variant"):
        run.Kernel(None, "matmul_persistent.sm_90a", e, True)


def test_estimate_counts_instrumented():
    tb = T._load("p7_triton_build_fu", ROOT / "hw/triton/build.py")
    k = "matmul_persistent_ws.sm_100a"
    m = T.meta(k)
    shapes = tb.trspec.SHAPES["matmul"] + [{"name": "8192x8192x512", "args": {"M": 8192, "N": 8192, "K": 512}}]
    e = {"meta": m, "shapes": shapes, "variants": {"original": {}}, "profile": None, "instrumented": {}}
    man = {"seeds": tb.SEEDS, "rounds": 3, "kernels": {k: e}}
    base = tb.estimate(man)["total_s"]
    e["instrumented"]["a"] = {"shapes": ["8192x8192x512"]}
    assert tb.estimate(man)["total_s"] > base


# ---------------------------------------------------------------- report pieces

def test_warps_and_ctas():
    ptx = (ROOT / "corpus/out/triton/matmul_persistent_ws.sm_100a.ptx").read_text()
    assert R.warps_per_cta(ptx, "matmul_kernel_tma_persistent") == 12
    coop = (ROOT / "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx").read_text()
    entry = [c["entry"] for c in json.loads((ROOT / "results/p7-profiles" / COOP / "MAP.json").read_text())["counters"]
             if c["i"] == 18][0]
    assert R.warps_per_cta(coop, entry) == 12
    cmap = {"counters": [{"i": 0, "entry": "e", "key": ["block", 0]}, {"i": 1, "entry": "e", "key": ["block", 1]}]}
    assert R.ctas({"counts": [1584, 5], "varying": []}, cmap, "e", 12)["C"] == 132
    c = R.ctas({"counts": [1585, 5], "varying": [0]}, cmap, "e", 12)
    assert not c["exact"] and c["varying"]


def test_closed_forms_reproduce_prereg():
    """Deviation 5's numbers are the closed forms at C = 132 / 148."""
    for key, spec in R.KERNELS.items():
        for shape, pre in spec["prereg"].items():
            for role in ("static", "profiled"):
                assert R.closed_form(spec["forms"][role], pre["T"], spec["C"]) == pre[role], (key, shape, role)


def test_dest_of_refuses(tmp_path):
    res = tmp_path / "p7-fu"
    assert R.dest_of("gemm_fu_h100.json", res) is None
    assert R.dest_of("p7-profiles/cutlass/x/h100.s.json", res) is None
    assert R.dest_of("p7-fu/cutlass/x.prof/h100.s.json", res) == (res / "cutlass/x.prof/h100.s.json").resolve()
    for bad in ("p7-fu/cutlass/../x/h100.s.json", "p7-fu/cutlass/x.prof/MAP.json", "p7-fu/a/b/c/d.json",
                "p7-fu/cutlass/x/h100.s.txt"):
        with pytest.raises(ValueError):
            R.dest_of(bad, res)
    with pytest.raises(ValueError):           # the real results tree: never under p7-profiles / p7-atf
        R.dest_of("p7-fu/cutlass/x/h100.s.json", ROOT / "results" / "p7-profiles")


def _round12_results(tmp: pathlib.Path, shape: str = "4096x4096x64", with_profiles: bool = True) -> pathlib.Path:
    """A results dir shaped like results/p7-fu, from coop_c1's round-1 profile and round-2 at-fences
    profiles at one round-1 shape (the scoring must reproduce round 2's measured = predicted)."""
    res = tmp / "p7-fu"
    for build, src in (("prof", ROOT / "results/p7-profiles" / COOP),
                       ("atf_rr_prof", ROOT / f"results/p7-atf/{COOP}.atf_rr_prof"),
                       ("atf_rr_static", ROOT / f"results/p7-atf/{COOP}.atf_rr_static")):
        d = res / "cutlass" / f"gemm_sm90_coop_c1.sm_90a.{build}"
        d.mkdir(parents=True)
        shutil.copy(src / "MAP.json", d / "MAP.json")
        if with_profiles:
            shutil.copy(src / f"h100.{shape}.json", d / f"h100.{shape}.json")
    return res


def _coop_spec(shape: str = "4096x4096x64", T_: int = 1024) -> dict:
    spec = json.loads(json.dumps(R.KERNELS[COOP]))
    spec["forms"] = {k: tuple(v) for k, v in spec["forms"].items()}
    spec["prereg"] = {shape: {"T": T_, "static": 11 * T_, "profiled": 12 * T_ - 8 * 132}}
    return spec


def test_prediction_table_on_round1_data(tmp_path):
    res = _round12_results(tmp_path)
    rows = R.prediction_table(res, {COOP: _coop_spec()})
    assert len(rows) == 1
    r = rows[0]
    assert r["ok"], json.dumps(r, default=str)[:2000]
    assert r["C"] == 132 and r["T"] == 1024 and not r["C_differs"]
    o = r["outputs"]
    assert o["static"]["total"] == 11264 and o["profiled"]["total"] == 12 * 1024 - 8 * 132
    assert o["static"]["at_fences"]["multiset_equal"] and o["profiled"]["at_fences"]["multiset_equal"]
    assert r["cheaper"] == "profiled"


def test_prediction_table_flags_a_wrong_count(tmp_path):
    res = _round12_results(tmp_path)
    p = res / "cutlass/gemm_sm90_coop_c1.sm_90a.atf_rr_prof/h100.4096x4096x64.json"
    raw = json.loads(p.read_text())
    raw["counts"][0] += 1
    p.write_text(json.dumps(raw))
    r = R.prediction_table(res, {COOP: _coop_spec()})[0]
    assert not r["ok"] and not r["outputs"]["profiled"]["at_fences"]["multiset_equal"]
    assert r["outputs"]["static"]["at_fences"]["ok"]


def test_prediction_table_missing_profile(tmp_path):
    res = _round12_results(tmp_path, with_profiles=False)
    r = R.prediction_table(res, {COOP: _coop_spec()})[0]
    assert not r["ok"] and "no profiling-copy profile" in r["why"]


def test_gates_summaries():
    g = R.gemm_gates({"ok": True, "sha256_ok": True, "cases": [
        {"variant": "prof", "shape": [8, 8, 8, 2], "pass": True, "exact_ok": True, "bitwise_equal_original": True,
         "reference_counts_zero": True, "varying": [3]}]})
    assert g["ok"] and g["cases"][0]["shape"] == "8x8x8" and g["cases"][0]["varying"] == [3]
    assert not R.gemm_gates({"ok": True, "cases": []})["ok"]
    t = R.triton_gates({"ok": False, "files_ok": True, "kernels": {"k": {"ok": False, "echo": {"ok": True},
        "originals": {"ok": True, "shapes": {"s": {"ok": True, "seeds_differ": True,
                                                   "seeds": {"1": {"deterministic": True, "ref_ok": True}}}}},
        "instrumented": {"a": {"ok": False, "shapes": {"s": {"ok": False, "launches": 3}}}}}}})
    assert not t["ok"] and t["kernels"]["k"]["instrumented"]["a"]["shapes"]["s"]["launches"] == 3


def test_build_report_from_a_raw_job(tmp_path, monkeypatch):
    """A synthetic H100 raw job file (the round-2 format) whose p7-fu files are round-1/2 data at one
    shape: unpacked next to the maps, scored, gated; the Triton build without files is reported."""
    shape = "4096x4096x64"
    res = _round12_results(tmp_path / "src", shape)
    dst = _round12_results(tmp_path / "dst", shape, with_profiles=False)
    files = {"env.json": json.dumps({"gpu_uuid": "GPU-x", "nvidia_smi_L": "GPU 0: H100"}),
             "run_all.json": json.dumps({"parts": {p: {"exit": 0, "sha256_ok": True, "wrote_result": True, "seconds": 1}
                                                   for p in ("gemm_fu_h100", "triton_fu_h100")}}),
             "gemm_fu_h100.json": json.dumps({"ok": True, "sha256_ok": True, "cases": [
                 {"variant": "prof", "shape": [4096, 4096, 64, 2], "pass": True}]}),
             "triton_fu_h100.json": json.dumps({"ok": True, "files_ok": True, "kernels": {}})}
    for p in res.rglob(f"h100.{shape}.json"):
        files[f"p7-fu/{p.relative_to(res)}"] = p.read_text()
    raw = {"submission": {"gpu": "h100", "job_id": "job-1"},
           "status": {"output": {"duration_s": 9, "files": {k: {"text": v} for k, v in files.items()}}}}
    rp = tmp_path / "job.json"
    rp.write_text(json.dumps(raw))
    monkeypatch.setitem(R.KERNELS, COOP, _coop_spec(shape))
    rep = R.build_report([rp], dst)
    assert len(rep["written"]) == 3
    assert rep["ok"]["gates"] and rep["ok"]["prediction"]
    assert not rep["ok"]["triton_round1"] and "missing" in rep["triton_round1"][0]["why"]
    assert [r["gpu"] for r in rep["triton_round1"]] == ["h100"]
    md = R.markdown(rep)
    assert "| gemm_sm90_coop_c1.sm_90a | 4096x4096x64 | 1024 | 132 (132) | static" in md


# ---------------------------------------------------------------- the built bundles (local gates)

BUNDLES = ["p7fu_h100", "p7fu_b200"]


@pytest.mark.parametrize("bundle", BUNDLES)
def test_bundle_files(bundle):
    d = ROOT / "build/jobs" / bundle
    if not (d / "parts.json").exists():
        pytest.skip(f"{bundle} not built")
    assert not list(d.rglob("__pycache__"))
    meta = json.loads((d / "parts.json").read_text())
    listed = {"parts.json", "run_all.py"}
    for p in meta["parts"]:
        part = json.loads((d / p / "part.json").read_text())
        listed.add(f"{p}/part.json")
        for rel, h in part["files"].items():
            assert sha(d / p / rel) == h, (p, rel)
            listed.add(f"{p}/{rel}")
    on_disk = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}
    assert on_disk == listed
    assert sha(d / "run_all.py") == sha(ROOT / "hw/ptxswap/run_all.py")
    man = json.loads((ROOT / f"build/jobs/{bundle}.manifest.json").read_text())
    assert man["job_timeout_s"] <= 300
    if bundle == "p7fu_h100":
        assert sha(d / "gemm_fu_h100/worker.py") == sha(ROOT / "hw/ptxswap/worker.py")
        plan = json.loads((d / "gemm_fu_h100/plan.json").read_text())
        assert plan["profile_root"] == "p7-fu"
        for p in plan["profiles"]:
            assert sha(d / "gemm_fu_h100" / p["map"]) == p["map_sha256"]
            assert (ROOT / f"results/p7-fu/cutlass/{p['name_arch']}/MAP.json").read_bytes() == \
                (d / "gemm_fu_h100" / p["map"]).read_bytes()
    for p in meta["parts"]:
        if p.startswith("triton"):
            m = json.loads((d / p / "manifest.json").read_text())
            assert m["profile_root"] == "p7-fu"
            for k, e in m["kernels"].items():
                for lab, x in e["instrumented"].items():
                    assert (ROOT / f"results/p7-fu/triton/{x['name_arch']}/MAP.json").read_bytes() == \
                        (d / p / x["map"]).read_bytes()
