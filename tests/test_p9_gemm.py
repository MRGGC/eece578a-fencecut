"""P9 GEMM timer (agent A): the spec writer, the record checks, the round order, the build gate's
parsers, and the toy spike (hw/p9/toy_time.cu: the same header, launch path and record format as
hw/p9/gemm_time.cu) run on the local GPU when nvcc and a GPU are present."""
from __future__ import annotations

import collections
import json
import pathlib
import shutil
import subprocess

import pytest

from hw.p9 import build_gemm, gemm_spec

ROOT = pathlib.Path(__file__).resolve().parents[1]

JOB = {
    "schema": "p9-job/1", "job": "p9-pilot-h100", "gpu": "h100", "order_seed": 9000,
    "defaults": {"rounds": 200, "warmup_s": 1.0, "time_budget_s": 60, "case_timeout_s": 120},
}


def case(**kw) -> dict:
    c = {
        "case": "coop_c1/4096x4096x64/s1", "harness": "gemm", "kernel": "coop_c1", "arch": "sm_90a",
        "shape": [4096, 4096, 64], "data_seed": 1, "L": 64, "rounds": 200, "baseline": "shipped",
        "harness_args": {"binary": "bin/gemm_time_coop_c1", "entry": "_ZN7cutlass13device_kernel..."},
        "variants": [
            {"name": "shipped", "cubin": "cubins/coop_c1/shipped.cubin", "expect": "exact"},
            {"name": "aa", "cubin": "cubins/coop_c1/shipped.cubin", "expect": "exact"},
            {"name": "native", "builtin": True, "expect": "exact"},
            {"name": "stripped", "cubin": "cubins/coop_c1/stripped.cubin", "expect": "any"},
        ],
    }
    c.update(kw)
    return c


README_SPEC = """job p9-pilot-h100
case coop_c1/4096x4096x64/s1
m 4096
n 4096
k 64
data_seed 1
L 64
rounds 200
warmup_s 1.0
time_budget_s 60
order_seed 9000
baseline shipped
entry _ZN7cutlass13device_kernel...
variant shipped exact cubins/coop_c1/shipped.cubin
variant aa exact cubins/coop_c1/shipped.cubin
variant native exact -
variant stripped any cubins/coop_c1/stripped.cubin
"""


# ---------------------------------------------------------------------------------- spec

def test_write_spec_readme_example(tmp_path):
    p = gemm_spec.write_spec(case(), JOB, tmp_path / "spec.txt")
    assert p.read_text() == README_SPEC
    back = gemm_spec.read_spec(p)
    assert back["m"] == "4096" and back["entry"] == "_ZN7cutlass13device_kernel..."
    assert [v["path"] for v in back["variants"]] == ["cubins/coop_c1/shipped.cubin", "cubins/coop_c1/shipped.cubin",
                                                     "-", "cubins/coop_c1/stripped.cubin"]


def test_write_spec_job_defaults():
    c = case()
    del c["rounds"]
    lines = gemm_spec.spec_lines(c, {**JOB, "defaults": {**JOB["defaults"], "rounds": 7, "L": 3}})
    assert "rounds 7" in lines and "L 64" in lines      # the case's L wins over the default
    del c["L"]
    lines = gemm_spec.spec_lines(c, {**JOB, "defaults": {**JOB["defaults"], "L": 3}})
    assert "L 3" in lines
    c["order_seed"] = 5
    assert "order_seed 5" in gemm_spec.spec_lines(c, {**JOB, "defaults": {**JOB["defaults"], "L": 3}})


def test_write_spec_root(tmp_path):
    lines = gemm_spec.spec_lines(case(), JOB, root=tmp_path)
    assert f"variant shipped exact {tmp_path}/cubins/coop_c1/shipped.cubin" in lines
    assert "variant native exact -" in lines


@pytest.mark.parametrize("change, msg", [
    ({"shape": [4096, 4096]}, "shape"),
    ({"shape": [4096, 0, 64]}, "shape"),
    ({"harness_args": {"binary": "x"}}, "entry"),
    ({"baseline": "nope"}, "baseline"),
    ({"harness": "triton"}, "harness"),
    ({"kernel": "coop_c9"}, "kernel"),
    ({"arch": "sm_100a"}, "sm_90a"),
    ({"variants": [{"name": "x", "builtin": True}]}, "native"),
    ({"variants": [{"name": "shipped", "cubin": "a b.cubin"}]}, "whitespace"),
    ({"variants": [{"name": "shipped", "cubin": "a"}, {"name": "shipped", "cubin": "b"}]}, "twice"),
    ({"variants": [{"name": "shipped", "cubin": "a", "expect": "maybe"}]}, "expect"),
    ({"variants": [{"name": "shipped"}]}, "cubin"),
    ({"L": 0}, ">= 1"),
])
def test_write_spec_rejects(change, msg):
    with pytest.raises(ValueError, match=msg):
        gemm_spec.spec_lines(case(**change), JOB)


def test_write_spec_needs_order_seed():
    job = {k: v for k, v in JOB.items() if k != "order_seed"}
    with pytest.raises(ValueError, match="order_seed"):
        gemm_spec.spec_lines(case(), job)


# ---------------------------------------------------------------------------------- records

def batch(**kw):
    r = {"rec": "batch", "job": "j", "case": "c", "harness": "gemm", "kernel": "coop_c1", "arch": "sm_90a",
         "shape": [1, 2, 3], "data_seed": 1, "variant": "aa", "round": 0, "pos": 0, "primer": False, "L": 4,
         "ms": 1.5, "enqueue_ms": 0.1, "gpu_uuid": "GPU-x", "t_s": 0.5}
    r.update(kw)
    return r


def test_check_records(tmp_path):
    case_rec = {"rec": "case", "job": "j", "case": "c", "harness": "gemm", "kernel": "k", "arch": "a", "shape": [],
                "data_seed": 1, "L": 1, "rounds_done": 0, "stopped_by": "error", "elapsed_s": 1.0, "launch": None,
                "variants": [], "ok": False, "error": "x", "gpu_uuid": ""}
    assert gemm_spec.check_records([batch(), case_rec]) == []
    bad = batch()
    del bad["t_s"]
    probs = gemm_spec.check_records([bad, batch(ms=0), {"rec": "what"},
                                     {**case_rec, "launch": {"grid": [1, 1, 1]}}])
    assert len(probs) == 4 and "t_s" in probs[0] and "ms" in probs[1] and "unknown" in probs[2] \
        and "launch" in probs[3]
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(batch()) + "\n\n" + json.dumps(case_rec) + "\n")
    assert [r["rec"] for r in gemm_spec.read_records(f)] == ["batch", "case"]


def test_round_order():
    for n in (1, 2, 5, 17):
        for r in range(20):
            o = gemm_spec.round_order(n, 9000, "coop_c1/4096x4096x64/s1", r)
            assert sorted(o) == list(range(n))
            assert o == gemm_spec.round_order(n, 9000, "coop_c1/4096x4096x64/s1", r)
    orders = {tuple(gemm_spec.round_order(6, 9000, "c", r)) for r in range(50)}
    assert len(orders) > 30                         # rounds differ
    assert gemm_spec.round_order(6, 9000, "c", 1) != gemm_spec.round_order(6, 9000, "d", 1) or \
        gemm_spec.round_order(6, 9000, "c", 2) != gemm_spec.round_order(6, 9000, "d", 2)
    # every position sees every variant about equally often
    first = collections.Counter(gemm_spec.round_order(4, 1, "x", r)[0] for r in range(4000))
    assert all(800 < first[i] < 1200 for i in range(4))


# ---------------------------------------------------------------------------------- build gate parsers

SASS = """
Fatbin elf code:
================
arch = sm_90a
code version = [1,8]

\tcode for sm_90a
\t\tFunction : _ZN7cutlass13device_kernelIXE
\t.headerflags\t@"EF_CUDA_SM90"
        /*0000*/                   LDC R1, c[0x0][0x28] ;           /* 0x00000a00ff017b82 */
        /*0010*/                   EXIT ;                           /* 0x000000000000794d */
\t\t..........


\t\tFunction : _Z14reference_gemmPKv
\t.headerflags\t@"EF_CUDA_SM90"
        /*0000*/                   EXIT ;                           /* 0x000000000000794d */
\t\t..........
"""


def test_sass_functions_and_compare():
    f = build_gemm.sass_functions(SASS)
    assert set(f) == {"_ZN7cutlass13device_kernelIXE", "_Z14reference_gemmPKv"}
    assert len(f["_ZN7cutlass13device_kernelIXE"]) == 3       # headerflags + 2 instructions
    g = build_gemm.compare_sass(f, f)
    assert g["native_sass_equals_p6_original"] and g["entry"] == "_ZN7cutlass13device_kernelIXE"
    other = dict(f)
    other["_ZN7cutlass13device_kernelIXE"] = f["_ZN7cutlass13device_kernelIXE"][:-1]
    g = build_gemm.compare_sass(f, other)
    assert not g["native_sass_equals_p6_original"] and not g["entry_sass_equal"]
    g = build_gemm.compare_sass(f, {"_ZN7cutlass13device_kernelIXE": f["_ZN7cutlass13device_kernelIXE"]})
    assert g["entry_sass_equal"] and not g["native_sass_equals_p6_original"]


ELF = """
.nv.info._ZN7cutlass13device_kernelIXE
\t<0x1>
\tAttribute:\tEIATTR_KPARAM_INFO
\tFormat:\tEIFMT_SVAL
\tValue:\tIndex : 0x0\tOrdinal : 0x0\tOffset  : 0x70\tSize    : 0x700
\t\tPointee's logAlignment : 0x0\tSpace : 0x0\tcbank : 0x1f\tParameter Space : CBANK\t
\t<0x2>
\tAttribute:\tEIATTR_MAX_THREADS
\tFormat:\tEIFMT_SVAL
\tValue:\t0x180 0x1 0x1

.nv.info._Z14reference_gemmPKv
\tAttribute:\tEIATTR_KPARAM_INFO
\tFormat:\tEIFMT_SVAL
\tValue:\tIndex : 0x0\tOrdinal : 0x1\tOffset  : 0x8\tSize    : 0x8
\tAttribute:\tEIATTR_KPARAM_INFO
\tFormat:\tEIFMT_SVAL
\tValue:\tIndex : 0x0\tOrdinal : 0x0\tOffset  : 0x0\tSize    : 0x8
"""


def test_elf_kernel_info():
    info = build_gemm.elf_kernel_info(ELF)
    assert info["_ZN7cutlass13device_kernelIXE"] == {"params": [(0, 0x700)], "max_threads": [384, 1, 1]}
    assert info["_Z14reference_gemmPKv"]["params"] == [(0, 8), (1, 8)]


def test_build_json_if_built():
    """The built timers (build/p9/bin/build.json, from hw/p9/build_gemm.py) passed both gates and
    left the corpus driver unchanged."""
    bj = ROOT / "build/p9/bin/build.json"
    if not bj.exists():
        pytest.skip("build/p9/bin/build.json not built")
    b = json.loads(bj.read_text())
    for c, row in b["configs"].items():
        assert row["ok"], c
        assert row["gate"]["native_sass_equals_p6_original"] and row["abi"]["ok"], c
        assert row["nvcc_cmd"][-2:] == [str(ROOT / "hw/p9/gemm_time.cu"), "-lcuda"]
        assert row["corpus_flags"] == row["nvcc_cmd"][1:1 + len(row["corpus_flags"])]
    assert b["driver_sha256"]["unchanged"]


# ---------------------------------------------------------------------------------- toy spike (local GPU)

def _gpu_arch() -> str | None:
    if not shutil.which("nvcc") or not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return "sm_" + out[0].replace(".", "") if out else None


ARCH = _gpu_arch()
needs_gpu = pytest.mark.skipif(ARCH is None, reason="no nvcc or no GPU")
TOY = ROOT / "hw/p9/toy_time.cu"
CAPPED = ROOT / "scripts/capped.sh"


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    d = tmp_path_factory.mktemp("toy")
    base = [str(CAPPED), "-m", "2G", "nvcc", f"-arch={ARCH}", "-O3", "-std=c++17"]
    subprocess.run(base + ["-o", str(d / "toy_time"), str(TOY), "-lcuda"], check=True, capture_output=True)
    for v in range(4):
        subprocess.run(base + ["-cubin", f"-DTOY_VARIANT={v}", "-o", str(d / f"v{v}.cubin"), str(TOY)], check=True,
                       capture_output=True)
    return d


def run_toy(d: pathlib.Path, name: str, variants: list[tuple[str, str, str]], **kw) -> tuple[int, list[dict], str]:
    spec = {"job": "toy-test", "case": f"toy/{name}", "m": 65536, "data_seed": 3, "L": 4, "rounds": 6,
            "warmup_s": 0.2, "time_budget_s": 60, "order_seed": 9000, "baseline": "shipped",
            "entry": "toy_kernel"}
    spec.update(kw)
    text = "".join(f"{k} {v}\n" for k, v in spec.items())
    text += "".join(f"variant {n} {e} {p}\n" for n, e, p in variants)
    (d / f"{name}.spec").write_text(text)
    rec = d / f"{name}.jsonl"
    rec.unlink(missing_ok=True)
    r = subprocess.run([str(d / "toy_time"), "--spec", f"{name}.spec", "--records", str(rec)], cwd=d,
                       capture_output=True, text=True, timeout=120)
    return r.returncode, gemm_spec.read_records(rec), r.stderr


VARIANTS = [("shipped", "exact", "v0.cubin"), ("aa", "exact", "v0.cubin"), ("native", "exact", "-"),
            ("slow", "exact", "v1.cubin"), ("wrong", "any", "v2.cubin")]


@needs_gpu
def test_toy_spike(toy):
    rc, recs, err = run_toy(toy, "main", VARIANTS)
    assert rc == 0, err
    assert gemm_spec.check_records(recs) == []
    names = [v[0] for v in VARIANTS]
    kinds = [r["rec"] for r in recs]
    assert kinds[:5] == ["check"] * 5 and kinds[5] == "warmup" and kinds[-6:] == ["check"] * 5 + ["case"]
    checks = {(r["variant"], r["phase"]): r for r in recs if r["rec"] == "check"}
    for n in names:
        for phase in ("before", "after"):
            c = checks[(n, phase)]
            assert c["ok"] == (n != "wrong") and c["expect"] == ("any" if n == "wrong" else "exact")
            assert c["detail"]["mismatches"] == (65536 if n == "wrong" else 0)
    assert len({checks[(n, "before")]["detail"]["d_hash"] for n in names if n != "wrong"}) == 1
    caserec = recs[-1]
    assert caserec["ok"] and caserec["error"] is None and caserec["stopped_by"] == "rounds"
    assert caserec["rounds_done"] == 6 and caserec["variants"] == names
    assert caserec["launch"] == {"grid": [256, 1, 1], "block": [256, 1, 1], "cluster": [1, 1, 1], "smem": 0}
    assert caserec["gpu_uuid"].startswith("GPU-") and len(caserec["gpu_uuid"]) == 40
    batches = [r for r in recs if r["rec"] == "batch"]
    by_round = collections.defaultdict(list)
    for b in batches:
        by_round[b["round"]].append(b)
    assert sorted(by_round) == list(range(7))           # round 0 recorded, rounds 1..6 counted
    for r, bs in by_round.items():
        order = gemm_spec.round_order(len(names), 9000, "toy/main", r)
        assert bs[0]["primer"] and bs[0]["pos"] == -1 and bs[0]["variant"] == names[order[0]]
        assert [b["variant"] for b in bs[1:]] == [names[i] for i in order]
        assert [b["pos"] for b in bs[1:]] == list(range(len(names)))
        assert not any(b["primer"] for b in bs[1:])
    assert all(b["L"] == 4 and b["ms"] > 0 and b["enqueue_ms"] >= 0 and b["shape"] == [65536] for b in batches)
    ts = [b["t_s"] for b in batches]
    assert ts == sorted(ts)
    # the slow variant is measurably slower than shipped within the same rounds
    ratio = sorted(next(b["ms"] for b in bs[1:] if b["variant"] == "slow") /
                   next(b["ms"] for b in bs[1:] if b["variant"] == "shipped") for r, bs in by_round.items() if r)
    assert ratio[len(ratio) // 2] > 1.5


@needs_gpu
def test_toy_param_size_rejected(toy):
    rc, recs, err = run_toy(toy, "badparam", [("shipped", "exact", "v0.cubin"), ("big", "exact", "v3.cubin")])
    assert rc == 1
    assert [r["rec"] for r in recs] == ["case"]
    assert not recs[0]["ok"] and "sizeof(Params)" in recs[0]["error"] and "variant big" in recs[0]["error"]
    assert gemm_spec.check_records(recs) == []


@needs_gpu
def test_toy_time_budget_and_exact_failure(toy):
    rc, recs, err = run_toy(toy, "budget", [("shipped", "exact", "v0.cubin"), ("wrong", "exact", "v2.cubin")],
                            rounds=10 ** 9, time_budget_s=1.0, warmup_s=0.0)
    assert rc == 2, err                                   # an `exact` variant failed its check
    c = recs[-1]
    assert c["stopped_by"] == "time_budget" and c["rounds_done"] >= 0 and not c["ok"]
    assert "wrong(before)" in c["error"] and "wrong(after)" in c["error"]
    rounds = {r["round"] for r in recs if r["rec"] == "batch"}
    assert rounds == set(range(c["rounds_done"] + 1))      # whole rounds only
    assert sum(r["rec"] == "batch" for r in recs) == 3 * (c["rounds_done"] + 1)


@needs_gpu
def test_toy_bad_spec(toy):
    rc, recs, err = run_toy(toy, "nobase", [("shipped", "exact", "v0.cubin")], baseline="other")
    assert rc == 1 and recs[-1]["rec"] == "case" and "baseline" in recs[-1]["error"]
