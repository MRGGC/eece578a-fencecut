"""P9 round loop (hw/p9/rounds.py) and the Python wrappers (hw/p9/time_*.py).

- the seeded order is reproducible; the primer and round 0 are recorded (the analysis drops them);
  only whole rounds count; the time budget stops after a whole round; records as README section 3;
  no flush inside a round;
- EventBatch's call sequence on a fake driver;
- the three wrappers end to end on fake devices (the laptop cannot load sm_90a cubins);
- a toy kernel on the laptop GPU through rounds.py + EventBatch, with both P7's trdrv and P6's cudrv
  (skipped without a GPU)."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import pathlib
import shutil
import statistics
import struct
import sys
from array import array

import pytest

from hw.p9 import rounds

ROOT = pathlib.Path(__file__).resolve().parents[1]

BATCH_KEYS = ["rec", "job", "case", "harness", "kernel", "arch", "shape", "data_seed", "variant", "round", "pos",
              "primer", "L", "ms", "enqueue_ms", "gpu_uuid", "t_s"]
CHECK_KEYS = ["rec", "job", "case", "variant", "phase", "expect", "ok", "detail", "gpu_uuid"]
WARMUP_KEYS = ["rec", "job", "case", "seconds", "batches", "gpu_uuid"]
CASE_KEYS = ["rec", "job", "case", "harness", "kernel", "arch", "shape", "data_seed", "L", "rounds_done",
             "stopped_by", "elapsed_s", "launch", "variants", "ok", "error", "gpu_uuid"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def job_case(names=("shipped", "aa", "or", "stripped"), rounds_=5, **kw):
    case = {"case": "k/1x2x3/s1", "harness": "triton", "kernel": "k", "arch": "sm_90a", "shape": [1, 2, 3],
            "data_seed": 1, "L": 3, "baseline": "shipped", "harness_args": {},
            "variants": [{"name": n, "cubin": f"c/{n}.cubin", "expect": "any" if n == "stripped" else "exact"}
                         for n in names]}
    case.update(kw)
    job = {"schema": "p9-job/1", "job": "jt", "gpu": "h100", "order_seed": 9000,
           "defaults": {"rounds": rounds_, "warmup_s": 0.0, "time_budget_s": 1e9, "case_timeout_s": 60},
           "cases": [case]}
    return job, case


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class MemWriter(rounds.RecordWriter):
    def __init__(self):
        super().__init__("/nonexistent")
        self.recs, self.flushes = [], []

    def flush(self):
        self.flushes.append(len(self.recs) + len(self.buf))
        self.recs += [json.loads(x) for x in self.buf]
        self.buf.clear()


def run_fake(job, case, ms=None, step=0.001, check_fail=(), raise_at=None, flush_s=rounds.FLUSH_S):
    clk = Clock()
    calls = []

    def launch_batch(v, L):
        calls.append(v)
        if raise_at is not None and len(calls) == raise_at:
            raise RuntimeError("boom")
        clk.t += step
        return (ms or {}).get(v, 1.0) * L, 0.01 * L

    def check(v):
        clk.t += step
        return v not in check_fail, {"d_hash": v}

    w = MemWriter()
    rec = rounds.run_case(job, case, launch_batch, check, w, gpu_uuid="GPU-x", clock=clk, flush_s=flush_s,
                          launch={"grid": [1, 1, 1], "block": [1, 1, 1], "cluster": [1, 1, 1], "smem": 0})
    return rec, w, calls


# ------------------------------------------------------------------ order

def test_round_order_reproducible_and_permutation():
    names = ["shipped", "aa", "or", "oa", "rd", "cold1"]
    a = [rounds.round_order(9000, "c", r, names) for r in range(50)]
    b = [rounds.round_order(9000, "c", r, names) for r in range(50)]
    assert a == b
    assert all(sorted(x) == sorted(names) for x in a)
    assert len({tuple(x) for x in a}) > 30                       # rounds differ
    assert a != [rounds.round_order(9001, "c", r, names) for r in range(50)]
    assert a != [rounds.round_order(9000, "d", r, names) for r in range(50)]
    first = {n: sum(x[0] == n for x in a) for n in names}
    assert min(first.values()) >= 2                              # every variant leads some rounds


def test_round_order_known_value():
    """The generator is frozen (the analysis may recompute an order): pin one value."""
    assert rounds.round_order(9000, "coop_c1/4096x4096x64/s1", 3, ["a", "b", "c", "d"]) == \
        rounds.round_order(9000, "coop_c1/4096x4096x64/s1", 3, ["a", "b", "c", "d"])
    import random
    want = ["a", "b", "c", "d"]
    random.Random("p9/9000/coop_c1/4096x4096x64/s1/3").shuffle(want)
    assert rounds.round_order(9000, "coop_c1/4096x4096x64/s1", 3, ["a", "b", "c", "d"]) == want


# ------------------------------------------------------------------ the loop

def test_run_case_records_and_whole_rounds():
    job, case = job_case(rounds_=5)
    rec, w, calls = run_fake(job, case)
    names = [v["name"] for v in case["variants"]]
    V = len(names)
    batches = [r for r in w.recs if r["rec"] == "batch"]
    assert rec["ok"] and rec["stopped_by"] == "rounds" and rec["rounds_done"] == 5 and rec["error"] is None
    assert len(batches) == 6 * (V + 1)                           # rounds 0..5, primer + V each
    for r in range(6):
        rb = [b for b in batches if b["round"] == r]
        assert [b["pos"] for b in rb] == [-1] + list(range(V))
        assert rb[0]["primer"] and not any(b["primer"] for b in rb[1:])
        order = rounds.round_order(9000, case["case"], r, names)
        assert [b["variant"] for b in rb[1:]] == order and rb[0]["variant"] == order[0]
    assert {b["round"] for b in batches} == set(range(6))        # round 0 recorded
    for b in batches:
        assert list(b) == BATCH_KEYS
        assert b["L"] == 3 and b["ms"] == 3.0 and b["shape"] == [1, 2, 3] and b["gpu_uuid"] == "GPU-x"
    checks = [r for r in w.recs if r["rec"] == "check"]
    assert [(c["variant"], c["phase"]) for c in checks] == [(n, "before") for n in names] + [(n, "after") for n in names]
    assert all(list(c) == CHECK_KEYS for c in checks)
    wu = [r for r in w.recs if r["rec"] == "warmup"]
    assert len(wu) == 1 and list(wu[0]) == WARMUP_KEYS and wu[0]["batches"] == V   # at least one pass
    assert list(rec)[:len(CASE_KEYS)] == CASE_KEYS and w.recs[-1] == rec
    assert [r["rec"] for r in w.recs].index("warmup") > max(i for i, r in enumerate(w.recs)
                                                              if r["rec"] == "check" and r["phase"] == "before")
    # t_s increases
    ts = [b["t_s"] for b in batches]
    assert ts == sorted(ts) and ts[0] > 0


def test_run_case_matches_agent_a_record_checker():
    gemm_spec = pytest.importorskip("hw.p9.gemm_spec")
    if not hasattr(gemm_spec, "check_records"):
        pytest.skip("no check_records")
    job, case = job_case(rounds_=3)
    _, w, _ = run_fake(job, case)
    assert gemm_spec.check_records(w.recs) == []


def test_time_budget_stops_after_whole_round():
    job, case = job_case(rounds_=1000)
    case["time_budget_s"] = 0.05
    rec, w, _ = run_fake(job, case, step=0.001)
    batches = [r for r in w.recs if r["rec"] == "batch"]
    assert rec["stopped_by"] == "time_budget" and rec["ok"]
    V = len(case["variants"])
    assert len(batches) == (rec["rounds_done"] + 1) * (V + 1)     # whole rounds only
    assert 0 < rec["rounds_done"] < 1000
    last = [b for b in batches if b["round"] == rec["rounds_done"]]
    assert len(last) == V + 1


def test_warmup_lasts_warmup_s():
    job, case = job_case(rounds_=1)
    case["warmup_s"] = 0.1
    _, w, calls = run_fake(job, case, step=0.001)
    wu = next(r for r in w.recs if r["rec"] == "warmup")
    V = len(case["variants"])
    assert wu["seconds"] >= 0.1 and wu["batches"] % V == 0 and wu["batches"] >= 0.1 / 0.001 - V


def test_exact_failure_and_any_failure():
    job, case = job_case(rounds_=2)
    rec, _, _ = run_fake(job, case, check_fail=("stripped",))      # expect any: the case stays ok
    assert rec["ok"] and rounds.exit_code(rec) == 0
    rec, w, _ = run_fake(job, case, check_fail=("or",))
    assert not rec["ok"] and rec["error"] == "exact check failed: or(before) or(after)"
    assert rounds.exit_code(rec) == 2 and rec["stopped_by"] == "rounds"
    assert sum(r["rec"] == "batch" for r in w.recs) == 3 * 5       # it still timed


def test_error_inside_rounds_leaves_case_record():
    job, case = job_case(rounds_=5)
    rec, w, _ = run_fake(job, case, raise_at=4 + 3)                # in round 0 (after the warm-up pass)
    assert not rec["ok"] and "RuntimeError: boom" in rec["error"] and rec["stopped_by"] == "error"
    assert rounds.exit_code(rec) == 1 and w.recs[-1]["rec"] == "case"
    assert not any(r["rec"] == "check" and r["phase"] == "after" for r in w.recs)


def test_bad_parameters_are_errors():
    job, case = job_case(L=0)
    rec, w, _ = run_fake(job, case)
    assert not rec["ok"] and "L must be" in rec["error"] and [r["rec"] for r in w.recs] == ["case"]
    job, case = job_case(names=("shipped", "shipped"))
    rec, _, _ = run_fake(job, case)
    assert "distinct" in rec["error"]


def test_no_flush_inside_a_round():
    job, case = job_case(rounds_=40)
    V = len(case["variants"])
    _, w, _ = run_fake(job, case, step=0.01, flush_s=0.2)
    assert len(w.flushes) > 5
    for n in w.flushes:              # the record before every flush ends a phase or a whole round
        last = w.recs[n - 1]
        assert last["rec"] in ("check", "warmup", "case") or (last["rec"] == "batch" and last["pos"] == V - 1)


def test_record_writer_appends(tmp_path):
    p = tmp_path / "x" / "r.jsonl"
    w = rounds.RecordWriter(str(p))
    w.add({"a": 1})
    assert not p.exists()
    w.flush()
    w.add({"b": 2})
    w.flush()
    assert [json.loads(x) for x in p.read_text().splitlines()] == [{"a": 1}, {"b": 2}]


def test_case_params_defaults():
    job, case = job_case(rounds_=7)
    p = rounds.case_params(job, case)
    assert p["rounds"] == 7 and p["L"] == 3 and p["time_budget_s"] == 1e9
    case["rounds"] = 3
    assert rounds.case_params(job, case)["rounds"] == 3


# ------------------------------------------------------------------ EventBatch on a fake driver

class FakeDrv:
    class CudaError(RuntimeError):
        pass

    def __init__(self, fail_at=None):
        self.log = []
        self.fail_at = fail_at
        self.n = 0

    def fn(self, name):
        def f(*a):
            self.log.append(name)
            if name == "cuLaunchKernel":
                self.n += 1
                assert len(a) == 11 and a[9] == "PARAMS" and a[0] == "FUNC"
                assert [x.value for x in a[1:8]] == [4, 2, 1, 128, 1, 1, 1024]
                return 719 if self.n == self.fail_at else 0
            return 0
        return f

    def check(self, res, what):
        if res:
            raise self.CudaError(f"{what}: {res}")


class FakeEvDev:
    def event(self):
        return object()

    def elapsed_ms(self, a, b):
        return 1.5


def test_event_batch_sequence():
    drv = FakeDrv()
    eb = rounds.EventBatch(drv, FakeEvDev(), "STREAM")
    args = eb.prepare("FUNC", (4, 2), 128, 1024, "PARAMS")
    ms, enq = eb.run(args, 5)
    assert ms == 1.5 and enq >= 0
    assert drv.log == ["cuEventRecord"] + ["cuLaunchKernel"] * 5 + ["cuEventRecord", "cuEventSynchronize"]


def test_event_batch_launch_error():
    drv = FakeDrv(fail_at=3)
    eb = rounds.EventBatch(drv, FakeEvDev(), "STREAM")
    with pytest.raises(FakeDrv.CudaError, match="719"):
        eb.run(eb.prepare("FUNC", (4, 2, 1), (128, 1, 1), 1024, "PARAMS"), 5)


# ------------------------------------------------------------------ wrappers on fake devices

class FakeEventBatch:
    """Stands in for rounds.EventBatch on a fake device: L launches through dev.launch."""

    def __init__(self, drv, dev, stream):
        self.dev, self.stream = dev, stream

    def prepare(self, func, grid, block, smem, params):
        return (func, grid, block, params, smem)

    def run(self, args, L, what="batch"):
        f, g, b, p, s = args
        for _ in range(L):
            self.dev.launch(f, g, b, p, s, self.stream)
        return 0.01 * L, 0.001 * L


def _bundle_root(tmp: pathlib.Path) -> pathlib.Path:
    root = tmp / "bundle"
    (root / "lib" / "triton").mkdir(parents=True)
    for f in ("run.py", "trdrv.py", "trlayout.py", "trspec.py", "trref.py"):
        shutil.copy2(ROOT / "hw/triton" / f, root / "lib/triton" / f)
    (root / "lib" / "tilelang").mkdir(parents=True)
    for f in ("run.py", "cudrv.py"):
        shutil.copy2(ROOT / "hw/tilelang" / f, root / "lib/tilelang" / f)
    (root / "lib" / "fig2").mkdir(parents=True)
    shutil.copy2(ROOT / "runner/fig2.py", root / "lib/fig2/fig2.py")
    shutil.copy2(ROOT / "hw/triton/trdrv.py", root / "lib/fig2/trdrv.py")
    return root


def _records(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


def test_time_triton_fake_device(tmp_path, monkeypatch):
    tl = _load("p9_test_triton_launcher", ROOT / "tests/test_triton_launcher.py")
    root = _bundle_root(tmp_path)
    k = "matmul_persistent.sm_90a"
    m = tl.meta(k)
    ptx = (tl.CORPUS / f"{k}.ptx").read_text()
    entry = {"meta": {kk: m[kk] for kk in ("kernel", "signature", "constants", "metadata")}, "entry": m["entry"],
             "entry_header": tl.L.entry_header(ptx), "reqntid": tl.L.reqntid(ptx),
             "shapes": [{"name": "128x256x64", "args": {"M": 128, "N": 256, "K": 64}}],
             "variants": {"original": {"cubin": "x"}}}
    (root / "launch").mkdir()
    (root / "launch" / f"{k}.json").write_text(json.dumps(entry))
    blob = (tl.CORPUS / f"{k}.cubin").read_bytes()
    (root / "c").mkdir()
    (root / "c/shipped.cubin").write_bytes(blob)
    (root / "c/bad.cubin").write_bytes(blob + b"bad")
    variants = [{"name": "shipped", "cubin": "c/shipped.cubin", "expect": "exact"},
                {"name": "aa", "cubin": "c/shipped.cubin", "expect": "exact"},
                {"name": "bad", "cubin": "c/bad.cubin", "expect": "any"}]
    case = {"case": f"{k}/128x256x64/s1", "harness": "triton", "kernel": k, "arch": "sm_90a",
            "shape": [128, 256, 64], "data_seed": 1, "L": 2, "baseline": "shipped",
            "harness_args": {"lib": "lib/triton", "launch": f"launch/{k}.json", "kernel": k}, "variants": variants}
    job = {"schema": "p9-job/1", "job": "jt", "gpu": "h100", "order_seed": 1,
           "defaults": {"rounds": 2, "warmup_s": 0.0, "time_budget_s": 60, "case_timeout_s": 60}, "cases": [case]}
    (root / "job.json").write_text(json.dumps(job))
    run = rounds.load_module("p9_triton_run", str(root / "lib/triton/run.py"))
    fake = tl.FakeDev()
    fake.bad_sha = hashlib.sha256(blob + b"bad").hexdigest()
    monkeypatch.setattr(run.trdrv, "Device", lambda *_: fake)

    def encode(addr, a):
        tm = run.trdrv.aligned(run.trdrv.TensorMap, 64)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.trdrv, "encode_tiled", encode)
    monkeypatch.setattr(rounds, "EventBatch", FakeEventBatch)
    from hw.p9 import time_triton
    out = tmp_path / "r.jsonl"
    try:
        code = time_triton.main(["--job", str(root / "job.json"), "--case", case["case"], "--records", str(out)])
    finally:
        sys.modules.pop("p9_triton_run", None)
    recs = _records(out)
    cr = recs[-1]
    assert code == 0 and cr["rec"] == "case" and cr["ok"], cr
    assert cr["echo"]["ok"] and cr["golden"]["reference_ok"] and cr["inputs_intact"]
    assert cr["launch"] == {"grid": [1, 1, 1], "block": [256, 1, 1], "cluster": [1, 1, 1], "smem": m["metadata"]["shared"]}
    checks = {(c["variant"], c["phase"]): c for c in recs if c["rec"] == "check"}
    assert checks[("aa", "before")]["ok"] and checks[("shipped", "after")]["ok"]
    assert not checks[("bad", "before")]["ok"] and checks[("bad", "before")]["detail"]["mismatches"] >= 1
    assert sum(r["rec"] == "batch" for r in recs) == 3 * 4
    # aa is its own module: the fake saw three loads (shipped twice, bad once)
    kinds = [s for kind, s in fake.launches if kind == "kernel"]
    assert fake.bad_sha in kinds


class FakeTLDev:
    """The driver calls hw/tilelang/run.py makes, on host memory; the kernel writes a function of the
    inputs (and garbage for the 'bad' cubin)."""

    def __init__(self, bad):
        self.mem, self.next, self.bad = {}, 1 << 32, bad
        self.loads = 0

    def info(self):
        return {"name": "Fake H100", "uuid": "GPU-fake-tl", "cc": [9, 0], "sm_count": 132}

    def attr(self, a):
        return 9

    def alloc(self, n):
        a = self.next
        self.mem[a] = bytearray(n)
        self.next += n + 0x10000
        return a

    def h2d(self, p, d):
        self.mem[p][:len(d)] = d

    def d2h(self, p, n, stream=None):
        return bytes(self.mem[p][:n])

    def memset8(self, p, b, n, stream=None):
        self.mem[p][:n] = bytes([b]) * n

    def load_module(self, blob):
        self.loads += 1
        return {"blob": blob}

    def function(self, mod, name):
        assert name == "main_kernel"
        return {"bad": mod["blob"] == self.bad}

    def set_max_dynamic_smem(self, f, n):
        pass

    def func_attr(self, f, a):
        return 0

    def occupancy(self, f, b, s):
        return 1

    def stream(self):
        return object()

    def event(self):
        return object()

    def record(self, e, s):
        pass

    def elapsed_ms(self, a, b):
        return 0.01

    def wait(self, s, t, what):
        pass

    def launch(self, f, grid, block, params, smem, stream):
        # issue2634_dense: params (A_desc, B_desc, C); the fake tensor maps hold the addresses
        a = struct.unpack_from("<Q", ctypes.string_at(params[0], 8))[0]
        b = struct.unpack_from("<Q", ctypes.string_at(params[1], 8))[0]
        c = struct.unpack_from("<Q", ctypes.string_at(params[2], 8))[0]
        import numpy as np
        A = np.frombuffer(bytes(self.mem[a]), dtype=np.float16).reshape(256, 256).astype(np.float32)
        B = np.frombuffer(bytes(self.mem[b]), dtype=np.float16).reshape(256, 256).astype(np.float32)
        C = (A @ (B + 3)).astype(np.float32)
        if f["bad"]:
            C[0, 0] += 1
        self.mem[c][:] = C.tobytes()


def test_time_tilelang_fake_device(tmp_path, monkeypatch):
    root = _bundle_root(tmp_path)
    (root / "c").mkdir()
    (root / "c/s.cubin").write_bytes(b"shipped")
    (root / "c/r.cubin").write_bytes(b"rs")
    (root / "c/b.cubin").write_bytes(b"bad")
    variants = [{"name": "shipped", "cubin": "c/s.cubin", "expect": "exact"},
                {"name": "aa", "cubin": "c/s.cubin", "expect": "exact"},
                {"name": "rs", "cubin": "c/r.cubin", "expect": "exact"},
                {"name": "bad", "cubin": "c/b.cubin", "expect": "exact"}]
    case = {"case": "issue2634_dense.sm_90a/256x256x256/s1", "harness": "tilelang", "kernel": "issue2634_dense.sm_90a",
            "arch": "sm_90a", "shape": [], "data_seed": 3, "L": 2, "baseline": "shipped",
            "harness_args": {"lib": "lib/tilelang", "kernel": "issue2634_dense.sm_90a"}, "variants": variants}
    job = {"schema": "p9-job/1", "job": "jt", "gpu": "h100", "order_seed": 1,
           "defaults": {"rounds": 2, "warmup_s": 0.0, "time_budget_s": 60, "case_timeout_s": 60}, "cases": [case]}
    (root / "job.json").write_text(json.dumps(job))
    run = rounds.load_module("p9_tilelang_run", str(root / "lib/tilelang/run.py"))
    fake = FakeTLDev(b"bad")
    monkeypatch.setattr(run.cudrv, "Device", lambda *_: fake)

    def encode(dtype, addr, dims, strides, box, swz, l2):
        tm = run.cudrv.aligned(run.cudrv.TensorMap, 128)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.cudrv, "encode_tiled", encode)
    monkeypatch.setattr(rounds, "EventBatch", FakeEventBatch)
    from hw.p9 import time_tilelang
    out = tmp_path / "r.jsonl"
    try:
        code = time_tilelang.main(["--job", str(root / "job.json"), "--case", case["case"], "--records", str(out)])
    finally:
        sys.modules.pop("p9_tilelang_run", None)
    recs = _records(out)
    cr = recs[-1]
    assert code == 2 and not cr["ok"] and cr["error"] == "exact check failed: bad(before) bad(after)"
    assert cr["golden"]["reference_ok"] and cr["inputs_intact"] and cr["gpu_uuid"] == "GPU-fake-tl"
    assert cr["launch"] == {"grid": [2, 2, 1], "block": [256, 1, 1], "cluster": [1, 1, 1], "smem": 65536}
    assert fake.loads == 4                                          # aa: a module of its own
    checks = {(c["variant"], c["phase"]): c for c in recs if c["rec"] == "check"}
    assert checks[("rs", "before")]["ok"] and checks[("aa", "after")]["ok"]
    assert checks[("bad", "after")]["detail"]["mismatches"] == 1
    assert sum(r["rec"] == "batch" for r in recs) == 3 * 5


class FakeFig2Dev:
    """trdrv calls of time_fig2.py; the kernel computes fig2's expectation from the device inputs."""

    def __init__(self, fig2, bad):
        self.fig2, self.bad = fig2, bad
        self.mem, self.next = {}, 1 << 32
        self.launched = 0

    def info(self):
        return {"name": "Fake H100", "uuid": "GPU-fake-f2", "cc": [9, 0]}

    def alloc(self, n):
        a = self.next
        self.mem[a] = bytearray(n)
        self.next += n + 0x10000
        return a

    def h2d(self, p, d):
        self.mem[p][:len(d)] = d

    def d2h(self, p, n, stream=None):
        return bytes(self.mem[p][:n])

    def memset8(self, p, b, n, stream=None):
        self.mem[p][:n] = bytes([b]) * n

    def load_module(self, blob):
        return {"blob": blob}

    def function(self, mod, name):
        assert name == "fig2"
        return {"bad": mod["blob"] == self.bad}

    def func_attr(self, f, a):
        return 0

    def occupancy(self, f, b, s):
        return 1

    def stream(self):
        return object()

    def event(self):
        return object()

    def wait(self, s, t, w):
        pass

    def launch(self, f, grid, block, params, smem, stream):
        assert tuple(grid) == (64, 1, 1) and block == 128
        self.launched += 1
        ptr = lambda i: ctypes.c_uint64.from_address(params[i]).value
        n = ctypes.c_int.from_address(params[4]).value
        q = array("i", bytes(self.mem[ptr(0)]))
        k = array("i", bytes(self.mem[ptr(1)]))
        rare = list(array("i", bytes(self.mem[ptr(3)])))
        assert len(rare) == n
        if f["bad"]:
            rare = [0] * n
        self.mem[ptr(2)][:] = self.fig2.expected(q, k, rare).tobytes()


def test_time_fig2_fake_device(tmp_path, monkeypatch):
    root = _bundle_root(tmp_path)
    (root / "c").mkdir()
    (root / "c/rr.cubin").write_bytes(b"rr")
    (root / "c/none.cubin").write_bytes(b"none")
    variants = [{"name": "shipped", "cubin": "c/rr.cubin", "expect": "exact"},
                {"name": "aa", "cubin": "c/rr.cubin", "expect": "exact"},
                {"name": "none", "cubin": "c/none.cubin", "expect": "any"}]
    fig2 = rounds.load_module("p9_fig2", str(root / "lib/fig2/fig2.py"))
    flags = fig2.rare_pattern(8, 4)
    case = {"case": "fig2/it8_rare4/s1", "harness": "fig2", "kernel": "fig2", "arch": "sm_90a", "shape": [8, 4],
            "data_seed": 1, "L": 2, "baseline": "shipped",
            "harness_args": {"lib": "lib/fig2", "entry": "fig2",
                             "rare_iterations": [i for i, f in enumerate(flags) if f]}, "variants": variants}
    job = {"schema": "p9-job/1", "job": "jt", "gpu": "h100", "order_seed": 1,
           "defaults": {"rounds": 1, "warmup_s": 0.0, "time_budget_s": 60, "case_timeout_s": 60}, "cases": [case]}
    (root / "job.json").write_text(json.dumps(job))
    drv = rounds.load_module("p9_fig2_trdrv", str(root / "lib/fig2/trdrv.py"))
    fake = FakeFig2Dev(fig2, b"none")
    monkeypatch.setattr(drv, "Device", lambda *_: fake)
    monkeypatch.setattr(rounds, "EventBatch", FakeEventBatch)
    from hw.p9 import time_fig2
    out = tmp_path / "r.jsonl"
    try:
        code = time_fig2.main(["--job", str(root / "job.json"), "--case", case["case"], "--records", str(out)])
    finally:
        sys.modules.pop("p9_fig2", None)
        sys.modules.pop("p9_fig2_trdrv", None)
    recs = _records(out)
    cr = recs[-1]
    assert code == 0 and cr["ok"], cr
    assert cr["rare_iterations"] == case["harness_args"]["rare_iterations"] and cr["inputs_intact"]
    checks = {(c["variant"], c["phase"]): c for c in recs if c["rec"] == "check"}
    assert checks[("aa", "before")]["ok"] and not checks[("none", "before")]["ok"]
    assert checks[("none", "after")]["detail"]["wrong_words"] == 4 * 64 * (1024 // 8)
    assert sum(r["rec"] == "batch" for r in recs) == 2 * 4


def test_wrapper_setup_failure_writes_case_record(tmp_path):
    job, case = job_case()
    case["harness_args"] = {"lib": "lib/triton", "launch": "missing.json", "kernel": "k"}
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "lib" / "triton").mkdir(parents=True)
    for f in ("run.py", "trdrv.py", "trlayout.py", "trspec.py", "trref.py"):
        shutil.copy2(ROOT / "hw/triton" / f, tmp_path / "lib/triton" / f)
    from hw.p9 import time_triton
    out = tmp_path / "r.jsonl"
    try:
        code = time_triton.main(["--job", str(tmp_path / "job.json"), "--case", case["case"], "--records", str(out)])
    finally:
        sys.modules.pop("p9_triton_run", None)
    recs = _records(out)
    assert code == 1 and len(recs) == 1 and recs[0]["rec"] == "case" and not recs[0]["ok"]
    assert recs[0]["error"].startswith("setup: FileNotFoundError") and recs[0]["stopped_by"] == "error"


def test_variant_keys():
    from hw.p9.time_triton import variant_keys
    job, case = job_case()
    assert variant_keys(case) == {"shipped": "original", "aa": "aa", "or": "or", "stripped": "stripped"}
    case["variants"].append({"name": "native", "builtin": True})
    with pytest.raises(ValueError, match="builtin"):
        variant_keys(case)


# ------------------------------------------------------------------ the laptop GPU: a toy kernel

TOY_PTX = r"""
.version 7.8
.target sm_80
.address_size 64
.visible .entry toy(.param .u64 out, .param .u32 iters)
{
    .reg .pred %p;
    .reg .b32 %r<9>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [iters];
    SCALE
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r5, %r3, %r4, %r2;
    mov.u32 %r6, %r5;
    mov.u32 %r7, 0;
LOOP:
    setp.ge.u32 %p, %r7, %r1;
    @%p bra DONE;
    mad.lo.u32 %r6, %r6, 1664525, 1013904223;
    add.u32 %r7, %r7, 1;
    bra LOOP;
DONE:
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %r6;
    ret;
}
"""


def _gpu_driver(kind: str):
    path = ROOT / ("hw/triton/trdrv.py" if kind == "trdrv" else "hw/tilelang/cudrv.py")
    drv = _load(f"p9_toy_{kind}", path)
    try:
        dev = drv.Device(0)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no GPU: {e}")
    return drv, dev


@pytest.mark.parametrize("kind", ["trdrv", "cudrv"])
def test_toy_kernel_on_laptop_gpu(tmp_path, kind):
    """The wrappers' timing path on a real GPU: one module per variant (shipped and aa are the same
    PTX loaded twice; slow runs 3x the loop), shared buffers, rounds.run_case with EventBatch,
    README records. The slow variant must time slower than shipped in every round; aa ~ shipped."""
    drv, dev = _gpu_driver(kind)
    info = dev.info()
    blocks, threads, iters = 4 * info["sm_count"], 256, 4000
    n = blocks * threads
    srcs = {"shipped": TOY_PTX.replace("SCALE", ""), "aa": TOY_PTX.replace("SCALE", ""),
            "slow": TOY_PTX.replace("SCALE", "mul.lo.u32 %r1, %r1, 3;")}
    funcs = {}
    for v, src in srcs.items():
        mod = dev.load_module(src.encode() + b"\0")
        funcs[v] = dev.function(mod, "toy")
    out = dev.alloc(4 * n)
    params = drv.Params(ctypes.c_uint64(out), ctypes.c_uint32(iters))
    stream = dev.stream()
    eb = rounds.EventBatch(drv, dev, stream)
    args = {v: eb.prepare(f, (blocks, 1, 1), threads, 0, params.array) for v, f in funcs.items()}
    golden = {}

    def check(v):
        dev.memset8(out, 0xFF, 4 * n, stream)
        dev.launch(funcs[v], (blocks, 1, 1), threads, params.array, 0, stream)
        dev.wait(stream, 10.0, v)
        got = dev.d2h(out, 4 * n, stream)
        golden.setdefault("shipped", got if v == "shipped" else None)
        return got == golden["shipped"], {"d_hash": hashlib.sha256(got).hexdigest()}

    job, case = job_case(names=("shipped", "aa", "slow"), rounds_=12)
    case["variants"][2]["expect"] = "any"
    case.update(L=20, warmup_s=0.2, harness="toy", arch="sm_89")
    w = rounds.RecordWriter(str(tmp_path / "records.jsonl"))
    rec = rounds.run_case(job, case, lambda v, L: eb.run(args[v], L, v), check, w, gpu_uuid=info["uuid"],
                          launch={"grid": [blocks, 1, 1], "block": [threads, 1, 1], "cluster": [1, 1, 1], "smem": 0})
    if hasattr(dev, "free"):   # cudrv has no cuMemFree
        dev.free(out)
    recs = _records(tmp_path / "records.jsonl")
    assert rec["ok"] and rec["rounds_done"] == 12, rec
    checks = {(c["variant"], c["phase"]): c["ok"] for c in recs if c["rec"] == "check"}
    assert checks[("aa", "before")] and checks[("aa", "after")] and not checks[("slow", "before")]
    batches = [b for b in recs if b["rec"] == "batch"]
    assert all(list(b) == BATCH_KEYS for b in batches) and len(batches) == 13 * 4
    assert all(b["ms"] > 0 and b["enqueue_ms"] > 0 and b["gpu_uuid"] == info["uuid"] for b in batches)
    by = {}
    for b in batches:
        if not b["primer"] and b["round"] > 0:
            by.setdefault(b["round"], {})[b["variant"]] = b["ms"]
    slow = [r["slow"] / r["shipped"] for r in by.values()]
    aa = [r["aa"] / r["shipped"] for r in by.values()]
    assert min(slow) > 1.5, slow
    assert 0.8 < statistics.median(aa) < 1.25, aa
    # host-bound check data: enqueue time per launch is far below GPU time per launch here
    assert statistics.median(b["enqueue_ms"] / b["ms"] for b in batches) < 0.5
