"""P9 job plumbing: hw/p9/envlog.py (env.json, the nvidia-smi sampler), hw/p9/run_job.py (one child
per case, watchdog, merged records, case records for crashed children), hw/p9/bundle.py (job.json,
file hashes, limits, the --dry run with the fake harness). No GPU and no Runpod job."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import stat
import sys
import time

import pytest

from hw.p9 import bundle, envlog, run_job

ROOT = pathlib.Path(__file__).resolve().parents[1]

FAKE_SMI = r'''#!PYTHON
import signal, sys, time
args = sys.argv[1:]
if any(a.startswith("--query-gpu=timestamp") for a in args):
    signal.signal(signal.SIGTERM, lambda *_: (sys.stdout.flush(), sys.exit(0)))
    print("timestamp, clocks.current.sm [MHz], clocks.current.memory [MHz], temperature.gpu, power.draw [W], "
          "clocks_throttle_reasons.active", flush=True)
    while True:
        print("2026/12/06 00:00:00.000, 1980 MHz, 2619 MHz, 40, 300.00 W, 0x0000000000000000", flush=True)
        time.sleep(0.05)
q = next(a for a in args if a.startswith("--query"))
if q.startswith("--query-gpu="):
    print("NVIDIA H100 80GB HBM3, GPU-11111111-2222-3333-4444-555555555555, 570.00, 00000000:18:00.0, 1980, 2619, "
          "345, 2619, 0, 81559, 30, 70.00")
elif q.startswith("--query-compute-apps="):
    pass
'''


@pytest.fixture
def fake_smi(tmp_path):
    p = tmp_path / "nvidia-smi"
    p.write_text(FAKE_SMI.replace("PYTHON", sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def _records(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------ envlog

def test_envlog_with_fake_smi(tmp_path, fake_smi):
    out = tmp_path / "out"
    log = envlog.EnvLog(str(out), "j1", smi=fake_smi, probe=False)
    env = log.start()
    assert env["gpu_uuid"] == env["uuid"] == "GPU-11111111-2222-3333-4444-555555555555"
    assert env["max_sm_clock_mhz"] == "1980" and env["max_mem_clock_mhz"] == "2619"
    assert env["name"] == "NVIDIA H100 80GB HBM3" and env["driver"] == "570.00" and "sm_count" in env
    assert log.sampler.alive()
    time.sleep(0.4)
    env = log.stop()
    assert not env["errors"], env["errors"]
    assert env["sampler"]["exit"] == 0 and env["sampler"]["lines"] >= 3
    lines = (out / "smi.csv").read_text().splitlines()
    assert lines[0].startswith("timestamp") and len(lines) == env["sampler"]["lines"]
    saved = json.loads((out / "env.json").read_text())
    assert saved["start"]["gpus"][0]["clocks.max.sm"] == "1980" and saved["end"]["utc"] > saved["start"]["utc"]
    assert saved["start"]["compute_apps"] == [] and saved["job"] == "j1"


def test_envlog_missing_smi(tmp_path):
    out = tmp_path / "out"
    log = envlog.EnvLog(str(out), "j2", smi=str(tmp_path / "no-such-smi"), probe=False)
    env = log.start()
    assert env["uuid"] is None and any("no-such-smi" in e for e in env["errors"])
    assert "error" in env["sampler"]
    env = log.stop()
    assert json.loads((out / "env.json").read_text())["end"]["gpus"] == []


def test_sampler_command_is_the_readme_one():
    assert " ".join(envlog.SAMPLER_CMD) == (
        "nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
        "clocks_throttle_reasons.active --format=csv -lms 500")


def test_probe_runs_in_a_child():
    d = envlog.probe_device(timeout=60)
    assert "error" in d or (d["sm_count"] > 0 and d["uuid"].startswith("GPU-"))


# ------------------------------------------------------------------ run_job

def make_job(tmp: pathlib.Path, cases: list[dict], **defaults) -> pathlib.Path:
    d = {"rounds": 4, "warmup_s": 0.0, "time_budget_s": 60, "case_timeout_s": 60} | defaults
    job = {"schema": "p9-job/1", "job": "jj", "gpu": "h100", "order_seed": 9000, "defaults": d, "cases": cases}
    root = tmp / "bundle"
    root.mkdir(exist_ok=True)
    (root / "job.json").write_text(json.dumps(job))
    # the bundle's own hw/p9 (as bundle.py ships it), so that children import the code under test
    (root / "hw" / "p9").mkdir(parents=True, exist_ok=True)
    for f in bundle.P9_FILES + ("gemm_spec.py",):
        (root / "hw" / "p9" / f).write_bytes((ROOT / "hw" / "p9" / f).read_bytes())
    (root / "hw" / "__init__.py").write_text("")
    (root / "hw" / "p9" / "__init__.py").write_text("")
    return root / "job.json"


def case(name, harness="triton", variants=("shipped", "aa", "stripped"), **kw):
    c = {"case": name, "harness": harness, "kernel": name.split("/")[0], "arch": "sm_90a", "shape": [1, 2],
         "data_seed": 1, "L": 4, "baseline": "shipped", "harness_args": {},
         "variants": [{"name": v, "cubin": f"c/{v}.cubin", "expect": "any" if v == "stripped" else "exact"}
                      for v in variants]}
    c.update(kw)
    return c


def test_run_job_fake_end_to_end(tmp_path, fake_smi):
    job = make_job(tmp_path, [case("a/1x2/s1"), case("b/1x2/s1", harness="tilelang", shape=[]),
                              case("c/8x4/s1", harness="fig2", shape=[8, 4])])
    out = tmp_path / "out"
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--smi", fake_smi]) == 0
    recs = _records(out / "records.jsonl")
    cases = [r for r in recs if r["rec"] == "case"]
    assert [c["case"] for c in cases] == ["a/1x2/s1", "b/1x2/s1", "c/8x4/s1"] and all(c["ok"] for c in cases)
    assert sum(r["rec"] == "batch" for r in recs) == 3 * 5 * 4
    st = json.loads((out / "run_job.json").read_text())
    assert st["summary"] == {"cases": 3, "ok": 3, "timed_out": 0}
    assert all(c["exit"] == 0 and c["case_record_by"] == "child" for c in st["cases"])
    assert st["cases"][0]["records"] == {"check": 6, "warmup": 1, "batch": 20, "case": 1, "window": 1}
    wins = [r for r in recs if r["rec"] == "window"]
    assert [w["case"] for w in wins] == ["a/1x2/s1", "b/1x2/s1", "c/8x4/s1"]
    assert all(w["job"] == "jj" and w["start_utc"] < w["end_utc"] for w in wins)
    assert recs[-1]["rec"] == "window"
    env = json.loads((out / "env.json").read_text())
    assert env["sampler"]["exit"] == 0 and (out / "smi.csv").read_text().startswith("timestamp")
    assert not any(p.name.startswith(".case") for p in out.iterdir())


def test_run_job_crash_and_hang(tmp_path):
    job = make_job(tmp_path, [case("a/1x2/s1"), case("b/1x2/s1", case_timeout_s=2.0)])
    out = tmp_path / "out"
    t = time.time()
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--no-env", "--cases", "a/1x2/s1",
                         "--fake-arg=--crash"]) == 0
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--no-env", "--cases", "b/1x2/s1",
                         "--fake-arg=--hang"]) == 0
    assert time.time() - t < 30
    cases = [r for r in _records(out / "records.jsonl") if r["rec"] == "case"]
    a, b = cases
    assert not a["ok"] and a["stopped_by"] == "crash" and "exited with code 3" in a["error"]
    assert "crashing on purpose" in a["error"] and a["written_by"] == "run_job"
    assert not b["ok"] and b["stopped_by"] == "timeout" and b["error"].startswith("watchdog")
    assert b["variants"] == ["shipped", "aa", "stripped"] and b["L"] == 4 and b["shape"] == [1, 2]
    st = json.loads((out / "run_job.json").read_text())
    assert st["cases"][0]["timed_out"] and st["cases"][0]["case_record_by"] == "run_job"


STUB_GEMM = r'''#!PYTHON
"""Stub of gemm_time_<config>: reads the spec, appends README records (and one junk line)."""
import json, sys
a = sys.argv[1:]
spec, out = a[a.index("--spec") + 1], a[a.index("--records") + 1]
kv, variants = {}, []
for line in open(spec):
    k, _, v = line.strip().partition(" ")
    if k == "variant":
        variants.append(v.split()[0])
    else:
        kv[k] = v
with open(out, "a") as f:
    for v in variants:
        f.write(json.dumps({"rec": "check", "job": kv["job"], "case": kv["case"], "variant": v, "phase": "before",
                            "expect": "exact", "ok": True, "detail": None, "gpu_uuid": "GPU-stub"}) + "\n")
    f.write("not json\n")
    f.write(json.dumps({"rec": "case", "job": kv["job"], "case": kv["case"], "harness": "gemm", "kernel": "coop_c1",
                        "arch": "sm_90a", "shape": [int(kv["m"]), int(kv["n"]), int(kv["k"])], "data_seed": 1,
                        "L": int(kv["L"]), "rounds_done": int(kv["rounds"]), "stopped_by": "rounds", "elapsed_s": 0.1,
                        "launch": None, "variants": variants, "ok": True, "error": None, "gpu_uuid": "GPU-stub",
                        "spec_entry": kv["entry"]}) + "\n")
'''


def test_run_job_gemm_stub_binary(tmp_path):
    c = case("coop_c1/64x64x64/s1", harness="gemm", shape=[64, 64, 64], variants=("shipped", "aa"),
             harness_args={"binary": "bin/gemm_time_coop_c1", "entry": "_Zkernel"})
    c["variants"].insert(1, {"name": "native", "builtin": True, "expect": "exact"})
    job = make_job(tmp_path, [c])
    b = job.parent / "bin" / "gemm_time_coop_c1"
    b.parent.mkdir()
    b.write_text(STUB_GEMM.replace("PYTHON", sys.executable))
    b.chmod(0o644)                                   # run_job makes it executable
    out = tmp_path / "out"
    assert run_job.main(["--job", str(job), "--out", str(out), "--no-env"]) == 0
    recs = _records(out / "records.jsonl")
    assert recs[-1]["rec"] == "window"
    cr = recs[-2]
    assert cr["rec"] == "case" and cr["ok"] and cr["spec_entry"] == "_Zkernel" and cr["variants"] == ["shipped", "native", "aa"]
    assert cr["shape"] == [64, 64, 64] and cr["rounds_done"] == 4
    st = json.loads((out / "run_job.json").read_text())["cases"][0]
    assert st["bad_lines"] == 1 and st["cmd"][0] == "bin/gemm_time_coop_c1" and st["exit"] == 0
    spec = (out / "specs" / "0.spec").read_text()
    assert "variant native exact -" in spec and "entry _Zkernel" in spec


def test_run_job_refuses_tampered_bundle(tmp_path):
    job = make_job(tmp_path, [case("a/1x2/s1"), case("b/1x2/s1")])
    root = job.parent
    (root / "x.bin").write_bytes(b"x")
    (root / "bundle.json").write_text(json.dumps({"files": {"x.bin": hashlib.sha256(b"y").hexdigest(),
                                                            "gone": "0" * 64}}))
    out = tmp_path / "out"
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--no-env"]) == 0
    cases = [r for r in _records(out / "records.jsonl") if r["rec"] == "case"]
    assert len(cases) == 2 and all(not c["ok"] and "bundle file check failed" in c["error"] for c in cases)


def test_run_job_shortens_late_cases(tmp_path):
    """job_budget_s 12: the first case's time budget is cut to 12 - RESERVE_S (it stops cleanly after a
    whole round, by time_budget); the second finds less than MIN_CASE_S left and is not run."""
    job = make_job(tmp_path, [case("a/1x2/s1"), case("b/1x2/s1")], job_budget_s=12, rounds=10**9)
    out = tmp_path / "out"
    t = time.time()
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--no-env", "--fake-arg=--sleep=0.001"]) == 0
    assert time.time() - t < 12
    a, b = [r for r in _records(out / "records.jsonl") if r["rec"] == "case"]
    assert a["ok"] and a["stopped_by"] == "time_budget" and a["params"]["time_budget_s"] < 12 - run_job.RESERVE_S + 0.5
    assert not b["ok"] and "job budget" in b["error"]
    st = json.loads((out / "run_job.json").read_text())
    assert "--time-budget-s" in st["cases"][0]["cmd"] and st["cases"][0]["time_budget_s_shortened"] <= 4.0


def test_run_job_budget_skips(tmp_path):
    job = make_job(tmp_path, [case("a/1x2/s1"), case("b/1x2/s1")], job_budget_s=5)
    out = tmp_path / "out"
    assert run_job.main(["--job", str(job), "--out", str(out), "--fake", "--no-env"]) == 0
    cases = [r for r in _records(out / "records.jsonl") if r["rec"] == "case"]
    assert all("job budget" in c["error"] for c in cases)


# ------------------------------------------------------------------ bundle

def fake_manifest(tmp: pathlib.Path) -> dict:
    """Cubins are tmp files with distinct bytes; triton and tilelang point at the real P7/P6 parts."""
    def cub(k, v, data=None):
        p = tmp / "cub" / k / f"{v}.cubin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data or f"{k}.{v}".encode())
        return {"name": v, "cubin": str(p), "cubin_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "expect": "any" if v == "stripped" else "exact", "aliases": [],
                "role": {"stripped": "anchor"}.get(v, "control" if v.startswith("cold") else "placement")}
    ks = []
    gem = [cub("coop_c1", v) for v in ("shipped", "or", "oa", "stripped", "cold1", "cold2", "cold4", "da1")]
    gem[1]["aliases"] = ["os"]
    ks.append({"kernel": "coop_c1", "harness": "gemm", "arch": "sm_90a", "gpu": "h100", "entry": "_Zcoop",
               "launch_ref": None, "shapes": ["4096x4096x64", "2048x2048x2048"], "variants": gem})
    ks.append({"kernel": "attn_fwd.sm_90a", "harness": "triton", "arch": "sm_90a", "gpu": "h100",
               "launch_ref": {"part": "build/jobs/p7_parts/triton_h100_r2", "kernel": "attn_fwd.sm_90a"},
               "shapes": ["1x8x1024", "3x5x384"],
               "variants": [cub("attn", v) for v in ("shipped", "rr", "cold1")]})
    ks.append({"kernel": "fa_fwd.sm_90a", "harness": "tilelang", "arch": "sm_90a", "gpu": "h100",
               "launch_ref": {"part": "build/jobs/p6_parts/tilelang_h100", "kernel": "fa_fwd.sm_90a"},
               "shapes": ["b1h1s256d64"], "variants": [cub("fa", v) for v in ("shipped", "rs")]})
    ks.append({"kernel": "fig2", "harness": "fig2", "arch": "sm_90a", "gpu": "h100",
               "launch_ref": {"part": "build/jobs/p7_parts/fig2_r2_h100", "kernel": "fig2"},
               "shapes": ["it64_rare0", "it64_rare4"], "variants": [cub("fig2", v) for v in ("shipped", "none")]})
    ks.append({"kernel": "sm100_1sm_c1", "harness": "gemm", "arch": "sm_100a", "gpu": "b200", "entry": "_Z",
               "launch_ref": None, "shapes": ["4096x4096x64"], "variants": [cub("sm100", "shipped")]})
    return {"schema": "p9-variants/1", "kernels": ks}


def bin_dir(tmp: pathlib.Path) -> pathlib.Path:
    d = tmp / "bin"
    d.mkdir(exist_ok=True)
    p = d / "gemm_time_coop_c1"
    p.write_text(STUB_GEMM.replace("PYTHON", sys.executable))
    p.chmod(0o755)
    (d / "build.json").write_text("{}")
    return d


def desc(**kw):
    d = {"job": "p9-test", "gpu": "h100", "order_seed": 9000,
         "defaults": {"rounds": 10, "warmup_s": 0.0, "time_budget_s": 20, "case_timeout_s": 60},
         "kernels": [{"kernel": "coop_c1", "shapes": ["4096x4096x64"], "L": 8},
                     {"kernel": "attn_fwd.sm_90a", "shapes": ["3x5x384"], "data_seeds": [1, 2], "L": {"3x5x384": 16}},
                     {"kernel": "fa_fwd.sm_90a", "L": 4},
                     {"kernel": "fig2", "shapes": ["it64_rare4"]}]}
    d.update(kw)
    return d


def test_bundle_build(tmp_path):
    dest = tmp_path / "jobs" / "p9-test"
    res = bundle.build(desc(), fake_manifest(tmp_path), dest, bin_dir(tmp_path))
    job = json.loads((dest / "job.json").read_text())
    assert job["schema"] == "p9-job/1" and job["job"] == "p9-test" and job["order_seed"] == 9000
    assert job["defaults"]["job_budget_s"] == res["client_timeout_s"] - 20 <= 460
    assert res["client_timeout_s"] >= 120
    cases = {c["case"]: c for c in job["cases"]}
    assert list(cases) == ["coop_c1/4096x4096x64/s1", "attn_fwd.sm_90a/3x5x384/s1", "attn_fwd.sm_90a/3x5x384/s2",
                           "fa_fwd.sm_90a/b1h1s256d64/s1", "fig2/it64_rare4/s1"]
    g = cases["coop_c1/4096x4096x64/s1"]
    assert g["shape"] == [4096, 4096, 64] and g["L"] == 8 and g["harness_args"] == {"binary": "bin/gemm_time_coop_c1",
                                                                                     "entry": "_Zcoop"}
    names = [v["name"] for v in g["variants"]]
    assert names[:3] == ["shipped", "aa", "native"] and "da1" in names and g["variants"][2] == {
        "name": "native", "builtin": True, "expect": "exact"}
    vs = {v["name"]: v for v in g["variants"]}
    assert vs["aa"]["cubin"] == vs["shipped"]["cubin"] and vs["stripped"]["expect"] == "any"
    t = cases["attn_fwd.sm_90a/3x5x384/s2"]
    assert t["shape"] == [3, 5, 384] and t["data_seed"] == 2 and t["L"] == 16
    assert t["harness_args"]["shape_name"] == "3x5x384" and t["harness_args"]["lib"] == "lib/triton"
    launch = json.loads((dest / t["harness_args"]["launch"]).read_text())
    assert "variants" not in launch and launch["entry_header"] and launch["launch_ref"]["kernel"] == "attn_fwd.sm_90a"
    tl = cases["fa_fwd.sm_90a/b1h1s256d64/s1"]
    assert tl["shape"] == [] and tl["harness_args"]["kernel"] == "fa_fwd.sm_90a"
    f = cases["fig2/it64_rare4/s1"]
    from runner import fig2
    flags = fig2.rare_pattern(64, 4)
    assert f["shape"] == [64, 4] and f["harness_args"]["rare_iterations"] == [i for i, x in enumerate(flags) if x]
    assert f["L"] == 34                                              # ceil(1 ms / 30 us)
    meta = json.loads((dest / "bundle.json").read_text())
    for rel, h in meta["files"].items():
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == h
    for rel in ("hw/p9/run_job.py", "hw/p9/rounds.py", "hw/p9/gemm_spec.py", "lib/triton/run.py", "lib/tilelang/cudrv.py",
                "lib/fig2/fig2.py", "lib/fig2/trdrv.py", "bin/gemm_time_coop_c1", "bin/build.json", "job.json"):
        assert rel in meta["files"], rel
    assert os.access(dest / "bin/gemm_time_coop_c1", os.X_OK)
    assert res["request_bytes"] < bundle.PAYLOAD_LIMIT and res["estimate_s"] <= bundle.MAX_EST_S
    cmd, worst = bundle.client_command(res, dest, None)
    assert f"--timeout {res['client_timeout_s']}" in cmd and cmd.endswith("-- python3 -m hw.p9.run_job --job job.json --out out")
    assert 0 < worst < 1.0


def test_bundle_controls_only_and_subset(tmp_path):
    dest = tmp_path / "jobs" / "pilot"
    bundle.build(desc(controls_only=True), fake_manifest(tmp_path), dest, bin_dir(tmp_path))
    job = json.loads((dest / "job.json").read_text())
    names = {c["kernel"]: [v["name"] for v in c["variants"]] for c in job["cases"]}
    assert names["coop_c1"] == ["shipped", "aa", "native", "cold1", "cold2", "cold4"]
    assert names["attn_fwd.sm_90a"] == ["shipped", "aa", "cold1"] and names["fig2"] == ["shipped", "aa"]
    bundle.build(desc(variants=["shipped", "os", "stripped", "aa"], kernels=[{"kernel": "coop_c1", "L": 8}]),
                 fake_manifest(tmp_path), dest, bin_dir(tmp_path))
    job = json.loads((dest / "job.json").read_text())
    assert [v["name"] for v in job["cases"][0]["variants"]] == ["shipped", "aa", "native", "or", "stripped"]


def test_bundle_baseline_from_manifest(tmp_path):
    """fig2.sm_90a's baseline is "none" (expect any): it leads, aa is a second load of it (same file,
    same expect), the case's baseline is "none"; --controls-only keeps none, aa, cold1."""
    man = fake_manifest(tmp_path)
    f = next(k for k in man["kernels"] if k["kernel"] == "fig2")
    f["kernel"], f["baseline"] = "fig2.sm_90a", "none"
    f["variants"] = [v for v in f["variants"] if v["name"] != "shipped"]
    f["variants"][0]["expect"] = "any"
    p = tmp_path / "cub" / "fig2" / "rr.cubin"
    p.write_bytes(b"rr")
    f["variants"] += [{"name": "rr", "cubin": str(p), "expect": "exact"},
                      {"name": "cold1", "cubin": str(p.with_name("c1.cubin")), "expect": "exact"}]
    p.with_name("c1.cubin").write_bytes(b"c1")
    for controls in (False, True):
        dest = tmp_path / f"f{controls}"
        bundle.build(desc(kernels=[{"kernel": "fig2.sm_90a", "shapes": ["it64_rare4"]}], controls_only=controls),
                     man, dest, bin_dir(tmp_path))
        c = json.loads((dest / "job.json").read_text())["cases"][0]
        assert c["baseline"] == "none" and c["case"] == "fig2.sm_90a/it64_rare4/s1"
        vs = c["variants"]
        assert [v["name"] for v in vs] == (["none", "aa", "cold1"] if controls else ["none", "aa", "rr", "cold1"])
        assert vs[1]["cubin"] == vs[0]["cubin"] and vs[1]["expect"] == vs[0]["expect"] == "any"
    with pytest.raises(bundle.Refused, match="no baseline variant 'shipped'"):
        del f["baseline"]
        bundle.build(desc(kernels=[{"kernel": "fig2.sm_90a", "shapes": ["it64_rare4"]}]), man, tmp_path / "g",
                     bin_dir(tmp_path))


def test_bundle_failed_gates(tmp_path):
    man = fake_manifest(tmp_path)
    g = man["kernels"][0]["variants"]
    cold = {v["name"]: v for v in g}
    cold["cold1"]["gates"] = {"ptxas": True, "sasspos": False, "fence_pairs_expected": None,
                              "accepted": "coordinator 2026-12-06"}
    cold["oa"]["gates"] = {"ptxas": True, "placecheck": False}
    one = [{"kernel": "coop_c1", "shapes": ["4096x4096x64"], "L": 8}]
    with pytest.raises(bundle.Refused, match=r"coop_c1.oa: failed gates \['placecheck'\]"):
        bundle.build(desc(kernels=one), man, tmp_path / "a", bin_dir(tmp_path))
    res = bundle.build(desc(kernels=one, controls_only=True), man, tmp_path / "b", bin_dir(tmp_path))
    assert any("cold1: failed gates ['sasspos'], accepted" in n for n in res["notes"])
    assert any("accepted" in n for n in json.loads((tmp_path / "b" / "bundle.json").read_text())["notes"])
    res = bundle.build(desc(kernels=one, variants=["shipped", "oa"]), man, tmp_path / "c", bin_dir(tmp_path))
    assert any("oa: failed gates ['placecheck'], included because it was requested" in n for n in res["notes"])
    names = [v["name"] for v in json.loads((tmp_path / "c" / "job.json").read_text())["cases"][0]["variants"]]
    assert names == ["shipped", "native", "oa"]


def test_bundle_refusals(tmp_path):
    man = fake_manifest(tmp_path)
    b = bin_dir(tmp_path)
    with pytest.raises(bundle.Refused, match="estimated run time"):
        bundle.build(desc(defaults={"rounds": 100000, "warmup_s": 1, "time_budget_s": 400, "case_timeout_s": 500}),
                     man, tmp_path / "d1", b)
    with pytest.raises(bundle.Refused, match="not in the variant manifest"):
        bundle.build(desc(kernels=[{"kernel": "nope"}]), man, tmp_path / "d2", b)
    with pytest.raises(bundle.Refused, match="b200 kernel"):
        bundle.build(desc(kernels=[{"kernel": "sm100_1sm_c1"}]), man, tmp_path / "d3", b)
    man["kernels"][0]["variants"][1]["cubin_sha256"] = "0" * 64
    with pytest.raises(bundle.Refused, match="sha256"):
        bundle.build(desc(), man, tmp_path / "d4", b)
    with pytest.raises(bundle.Refused, match="no variant"):
        bundle.build(desc(variants=["shipped", "zz"]), fake_manifest(tmp_path), tmp_path / "d5", b)
    (b / "build.json").write_text(json.dumps({"configs": {"coop_c1": {"ok": True, "sha256": "0" * 64}}}))
    with pytest.raises(bundle.Refused, match="differs from build.json"):
        bundle.build(desc(), fake_manifest(tmp_path), tmp_path / "d7", b)
    sha = hashlib.sha256((b / "gemm_time_coop_c1").read_bytes()).hexdigest()
    (b / "build.json").write_text(json.dumps({"configs": {"coop_c1": {"ok": True, "sha256": sha,
                                                                     "gate": {"entry": "_Zother"}}}}))
    with pytest.raises(bundle.Refused, match="gate.entry"):
        bundle.build(desc(), fake_manifest(tmp_path), tmp_path / "d8", b)
    (b / "build.json").write_text("{}")
    with pytest.raises(bundle.Refused, match="not in the P7 part manifest"):
        bundle.build(desc(kernels=[{"kernel": "attn_fwd.sm_90a", "shapes": ["9x9x9"]}]), fake_manifest(tmp_path),
                     tmp_path / "d6", b)


def test_bundle_dry_run_end_to_end(tmp_path):
    """bundle.py --dry: run_job.py --fake on the built bundle (the shipped hw/p9 copies), every case
    leaves a case record; the gemm case writes its spec with agent A's gemm_spec.py."""
    dest = tmp_path / "jobs" / "p9-dry"
    bundle.build(desc(), fake_manifest(tmp_path), dest, bin_dir(tmp_path))
    d = bundle.dry_run(dest)
    assert d["exit"] == 0 and not d["missing_case_records"], d
    assert d["cases"] == 5 and d["cases_ok"] == 5, d["errors"]
    out = pathlib.Path(d["out"])
    assert "case coop_c1/4096x4096x64/s1" in (out / "specs" / "0.spec").read_text()
    assert (out / "env.json").is_file() and (out / "run_job.json").is_file()
    assert not (dest / "out").exists()
    recs = _records(out / "records.jsonl")
    try:
        from hw.p9 import gemm_spec
        # `window` (run_job's per-case wall-clock window) was added to README section 3 after
        # gemm_spec.check_records was written: checked here, left out of A's checker
        wins = [r for r in recs if r["rec"] == "window"]
        assert len(wins) == 5 and all(set(w) == {"rec", "job", "case", "start_utc", "end_utc"} for w in wins)
        assert gemm_spec.check_records([r for r in recs if r["rec"] != "window"]) == []
    except (ImportError, AttributeError):
        pass


def test_bundle_cli_requires_manifest(tmp_path, capsys):
    assert bundle.main(["--job", "x", "--gpu", "h100", "--kernels", "coop_c1", "--manifest",
                        str(tmp_path / "none.json")]) == 1
    assert "no variant manifest" in capsys.readouterr().err
