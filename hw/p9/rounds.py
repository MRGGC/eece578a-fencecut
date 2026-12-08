#!/usr/bin/env python3
"""P9 round loop of the Python harnesses (hw/p9/README.md sections 1 and 3). Stdlib only.

One case (kernel x shape x data seed) with variants V, one of them the baseline:
  check before (one launch per variant on a reset output, compared; a `check` record each)
  -> warm-up: round-robin passes over V, one batch per variant, until `warmup_s` has passed (at least
     one pass; one `warmup` record)
  -> rounds r = 0, 1, ...: the order of V is `round_order(order_seed, case, r, names)`; a primer batch
     of the round's first variant (pos -1, primer true), then one batch per variant (pos 0, 1, ...);
     every batch is recorded, round 0 too (the analysis drops it and the primers)
  -> stop after a whole round once `rounds` counted rounds (r >= 1) are done ("rounds"), or once
     `time_budget_s` has passed since the case started ("time_budget")
  -> check after; one `case` record, always (also on an error: ok false, error set).

The harness supplies the callables:
  launch_batch(variant, L) -> (ms, enqueue_ms)   L launches back to back between two events
  check(variant) -> (ok, detail)                  reset the output, launch once, compare
EventBatch below is the driver-API batch timer the three wrappers share.

Records are buffered and appended to the records file between rounds (at most every FLUSH_S
seconds) and at the end of the case, never inside a round. The case is `ok` when no error happened
and every `expect: exact` variant passed both checks (the same rule as hw/p9/p9_rounds.cuh); the
exit code of a wrapper is 0 (ok), 2 (an exact check failed) or 1 (an error).

Round order: random.Random(f"p9/{order_seed}/{case}/{r}").shuffle(names), names in the job's order
(Python's str seeding hashes with SHA-512, so the order is the same on every machine and Python 3).

`python3 -m hw.p9.rounds --job JOB --case CASE --records OUT --fake` runs one case of a job with a
fake harness (no GPU; synthetic times): the plumbing test of `run_job.py --dry`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

FLUSH_S = 5.0
CASE_KEYS = ("harness", "kernel", "arch", "shape", "data_seed")


def round_order(order_seed: int, case: str, r: int, names: list[str]) -> list[str]:
    """The variant order of round r (deterministic from order_seed, the case name and r)."""
    out = list(names)
    random.Random(f"p9/{order_seed}/{case}/{r}").shuffle(out)
    return out


def case_params(job: dict, case: dict) -> dict:
    """rounds, warmup_s, time_budget_s, case_timeout_s, L of a case: the case's own value, else the
    job's defaults."""
    d = job.get("defaults") or {}
    out = {}
    for k, default in (("rounds", 200), ("warmup_s", 1.0), ("time_budget_s", 60.0), ("case_timeout_s", 120.0)):
        out[k] = case.get(k, d.get(k, default))
    out["L"] = int(case.get("L", d.get("L", 1)))
    out["rounds"] = int(out["rounds"])
    return out


class RecordWriter:
    """Buffered JSONL appender: add() keeps a record in memory; flush() appends the buffer."""

    def __init__(self, path: str):
        self.path = path
        self.buf: list[str] = []
        self.written = 0

    def add(self, rec: dict) -> None:
        self.buf.append(json.dumps(rec, separators=(",", ":")))

    def flush(self) -> None:
        if not self.buf:
            return
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        with open(self.path, "a") as f:
            f.write("\n".join(self.buf) + "\n")
        self.written += len(self.buf)
        self.buf.clear()


def case_record(job: dict, case: dict, *, rounds_done: int, stopped_by: str, elapsed_s: float, launch,
                variants: list[str], ok: bool, error: str | None, gpu_uuid, extra: dict | None = None) -> dict:
    """A `case` record (README section 3); `extra` keys are appended after the standard ones."""
    p = case_params(job, case)
    rec = {"rec": "case", "job": job.get("job"), "case": case.get("case")}
    rec.update({k: case.get(k) for k in CASE_KEYS})
    rec.update({"L": p["L"], "rounds_done": rounds_done, "stopped_by": stopped_by, "elapsed_s": elapsed_s,
                "launch": launch, "variants": variants, "ok": ok, "error": error, "gpu_uuid": gpu_uuid})
    rec["params"] = {k: p[k] for k in ("rounds", "warmup_s", "time_budget_s")}
    for k, v in (extra or {}).items():
        rec.setdefault(k, v)
    return rec


def run_case(job: dict, case: dict, launch_batch, check, writer: RecordWriter, *, gpu_uuid=None, launch=None,
             extra: dict | None = None, clock=time.perf_counter, t0: float | None = None,
             flush_s: float = FLUSH_S, on_end=None) -> dict:
    """README section 1, steps 2-7, for one case. Returns the `case` record (also written).
    `extra`: more keys for the case record (a harness's own facts: reference check, echo, ...).
    on_end() -> dict: called after the after-checks (not after an error: the context may be gone);
    its keys are added to the case record (e.g. whether the inputs are intact).
    t0: when the case started (default: now, i.e. after the harness's setup); the time budget and
    every t_s count from it."""
    t0 = clock() if t0 is None else t0
    p = case_params(job, case)
    names = [v["name"] for v in case["variants"]]
    expect = {v["name"]: v.get("expect", "exact") for v in case["variants"]}
    head = {"job": job.get("job"), "case": case.get("case")}
    batch_head = {k: case.get(k) for k in CASE_KEYS}
    L = p["L"]
    state = {"rounds_done": 0, "stopped_by": "error"}
    failed: list[str] = []
    error = None

    def do_checks(phase: str) -> None:
        for v in names:
            ok, detail = check(v)
            if not ok and expect[v] == "exact":
                failed.append(f"{v}({phase})")
            writer.add({"rec": "check", **head, "variant": v, "phase": phase, "expect": expect[v],
                        "ok": bool(ok), "detail": detail, "gpu_uuid": gpu_uuid})

    def batch(v: str, r: int, pos: int, primer: bool) -> None:
        t_s = clock() - t0
        ms, enq = launch_batch(v, L)
        writer.add({"rec": "batch", **head, **batch_head, "variant": v, "round": r, "pos": pos, "primer": primer,
                    "L": L, "ms": ms, "enqueue_ms": enq, "gpu_uuid": gpu_uuid, "t_s": t_s})

    try:
        if L < 1:
            raise ValueError("L must be >= 1")
        if p["rounds"] < 1:
            raise ValueError("rounds must be >= 1")
        if not names or len(set(names)) != len(names):
            raise ValueError(f"variant names must be distinct and non-empty: {names}")
        do_checks("before")
        writer.flush()
        tw, n = clock(), 0
        while True:
            for v in names:
                launch_batch(v, L)
                n += 1
            if clock() - tw >= float(p["warmup_s"]):
                break
        writer.add({"rec": "warmup", **head, "seconds": clock() - tw, "batches": n, "gpu_uuid": gpu_uuid})
        writer.flush()
        last_flush = clock()
        r = 0
        while True:
            order = round_order(job.get("order_seed", 0), case["case"], r, names)
            batch(order[0], r, -1, True)
            for pos, v in enumerate(order):
                batch(v, r, pos, False)
            state["rounds_done"] = r
            if r >= p["rounds"]:
                state["stopped_by"] = "rounds"
                break
            if clock() - t0 >= float(p["time_budget_s"]):
                state["stopped_by"] = "time_budget"
                break
            if clock() - last_flush >= flush_s:
                writer.flush()       # between rounds only
                last_flush = clock()
            r += 1
        writer.flush()
        do_checks("after")
    except Exception as e:  # noqa: BLE001  (the case record carries it)
        error = f"{type(e).__name__}: {e}"
    extra = dict(extra or {})
    if on_end is not None and error is None:   # after an error the context may be gone
        try:
            extra.update(on_end() or {})
        except Exception as e:  # noqa: BLE001
            error = f"on_end: {type(e).__name__}: {e}"
    ok = error is None and not failed
    if error is None and failed:
        error = "exact check failed: " + " ".join(failed)
    rec = case_record(job, case, rounds_done=state["rounds_done"], stopped_by=state["stopped_by"],
                      elapsed_s=clock() - t0, launch=launch, variants=names, ok=ok, error=error,
                      gpu_uuid=gpu_uuid, extra=extra)
    writer.add(rec)
    writer.flush()
    return rec


def exit_code(rec: dict) -> int:
    """0 ok, 2 an exact check failed (no other error), 1 an error."""
    if rec.get("ok"):
        return 0
    return 2 if str(rec.get("error") or "").startswith("exact check failed") else 1


def fail_case(job: dict, case: dict, writer: RecordWriter, error: str, *, gpu_uuid=None, launch=None,
              t0: float | None = None, extra: dict | None = None, clock=time.perf_counter) -> dict:
    """The `case` record of a harness that failed before the round loop (setup, module load...)."""
    t0 = clock() if t0 is None else t0
    rec = case_record(job, case, rounds_done=0, stopped_by="error", elapsed_s=clock() - t0, launch=launch,
                      variants=[v["name"] for v in case.get("variants", [])], ok=False, error=error,
                      gpu_uuid=gpu_uuid, extra=extra)
    writer.add(rec)
    writer.flush()
    return rec


# ------------------------------------------------------------------ driver-API batch timer

class EventBatch:
    """cuEventRecord -> L x cuLaunchKernel -> cuEventRecord, cuEventSynchronize, cuEventElapsedTime.
    `drv` is the launcher's ctypes driver module (hw/triton/trdrv.py or hw/tilelang/cudrv.py: both
    have fn(), check() and Device.event()/record()/elapsed_ms()); `dev` its Device. The launch
    arguments are converted to ctypes once (prepare), so the loop costs one ctypes call per launch.
    enqueue_ms = time.perf_counter() around the L launch calls only."""

    def __init__(self, drv, dev, stream):
        import ctypes
        self.ct = ctypes
        self.drv, self.dev, self.stream = drv, dev, stream
        self.ev0, self.ev1 = dev.event(), dev.event()
        self._launch = drv.fn("cuLaunchKernel")
        self._record = drv.fn("cuEventRecord")
        self._sync = drv.fn("cuEventSynchronize")

    def prepare(self, func, grid, block, smem: int, params_array) -> tuple:
        c_uint = self.ct.c_uint
        g = tuple(grid) + (1,) * (3 - len(tuple(grid)))
        b = (tuple(block) if isinstance(block, (tuple, list)) else (block,))
        b = b + (1,) * (3 - len(b))
        return (func, c_uint(g[0]), c_uint(g[1]), c_uint(g[2]), c_uint(b[0]), c_uint(b[1]), c_uint(b[2]),
                c_uint(smem), self.stream, params_array, None)

    def run(self, args: tuple, L: int, what: str = "batch") -> tuple[float, float]:
        check, launch = self.drv.check, self._launch
        check(self._record(self.ev0, self.stream), "cuEventRecord")
        first = 0
        t = time.perf_counter()
        for _ in range(L):
            rc = launch(*args)
            if rc and not first:
                first = rc
        enqueue_ms = (time.perf_counter() - t) * 1e3
        check(first, f"cuLaunchKernel ({what})")
        check(self._record(self.ev1, self.stream), "cuEventRecord")
        check(self._sync(self.ev1), f"cuEventSynchronize ({what})")
        return self.dev.elapsed_ms(self.ev0, self.ev1), enqueue_ms


# ------------------------------------------------------------------ job helpers (wrappers)

def load_case(job_path: str, case_name: str) -> tuple[dict, dict, str]:
    """(job, case, bundle root) for a case name in a job.json."""
    with open(job_path) as f:
        job = json.load(f)
    root = os.path.dirname(os.path.abspath(job_path))
    for c in job.get("cases", []):
        if c.get("case") == case_name:
            return job, c, root
    raise KeyError(f"no case {case_name!r} in {job_path}")


def wrapper_args(argv=None, doc: str = "") -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, help="job.json (paths in it are relative to its directory)")
    ap.add_argument("--case", required=True, help="the case name")
    ap.add_argument("--records", required=True, help="JSONL file the records are appended to")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds per single launch (checks)")
    ap.add_argument("--time-budget-s", type=float, default=None,
                    help="override the case's time_budget_s (run_job.py: what is left of the job budget)")
    return ap.parse_args(argv)


def load_module(name: str, path: str):
    """Import a launcher file (hw/triton/run.py, ...) under its own module name; its directory goes
    first on sys.path, so its siblings (trdrv, cudrv, ...) import as the launcher expects."""
    import importlib.util
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path:
        sys.path.insert(0, d)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ARCH_CC = {"sm_90a": [9, 0], "sm_100a": [10, 0], "sm_89": [8, 9]}


def arch_ok(arch: str, cc) -> bool:
    want = ARCH_CC.get(arch)
    return want is None or list(cc) == want


def wrapper_main(build, argv=None, doc: str = "", hard_exit: bool = False) -> int:
    """Entry point of a wrapper: `build(root, job, case, timeout_s, ctx)` sets the harness up and
    returns an object with launch_batch(v, L), check(v), and optionally on_end(); it fills
    ctx["gpu_uuid"], ctx["launch"] and ctx["extra"] as it learns them (they go into the case record,
    also when the setup fails). Exit code: rounds.exit_code of the case record. hard_exit (the
    wrappers' __main__): after an error the process ends with os._exit, once its records are written
    (a faulted CUDA context must not be torn down normally; P7's run.py does the same)."""
    a = wrapper_args(argv, doc)
    job, case, root = load_case(a.job, a.case)
    if a.time_budget_s is not None:
        case = dict(case, time_budget_s=a.time_budget_s)
    w = RecordWriter(a.records)
    ctx: dict = {"gpu_uuid": None, "launch": None, "extra": {}}
    t_setup = time.perf_counter()
    try:
        h = build(root, job, case, a.timeout, ctx)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        ctx["extra"]["setup_s"] = round(time.perf_counter() - t_setup, 3)
        fail_case(job, case, w, f"setup: {type(e).__name__}: {e}", gpu_uuid=ctx["gpu_uuid"],
                  launch=ctx["launch"], extra=ctx["extra"])
        if hard_exit:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        return 1
    ctx["extra"]["setup_s"] = round(time.perf_counter() - t_setup, 3)
    rec = run_case(job, case, h.launch_batch, h.check, w, gpu_uuid=ctx["gpu_uuid"], launch=ctx["launch"],
                   extra=ctx["extra"], on_end=getattr(h, "on_end", None))
    print(json.dumps({k: rec.get(k) for k in ("case", "ok", "error", "rounds_done", "stopped_by", "elapsed_s")}))
    code = exit_code(rec)
    if hard_exit and code == 1:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    return code


# ------------------------------------------------------------------ fake harness (plumbing test)

def fake_main(argv=None) -> int:
    """One case with synthetic batch times (no GPU): `ms` = L x a per-variant base time x a slow
    drift, with a little seeded noise. A variant whose name starts with `stripped` fails its check
    (as the real anchor does)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to sleep per batch (default none)")
    ap.add_argument("--crash", action="store_true", help="exit without a case record (run_job test)")
    ap.add_argument("--time-budget-s", type=float, default=None)
    ap.add_argument("--hang", action="store_true", help="sleep forever (run_job watchdog test)")
    a = ap.parse_args(argv)
    job, case, _ = load_case(a.job, a.case)
    if a.time_budget_s is not None:
        case = dict(case, time_budget_s=a.time_budget_s)
    if a.crash:
        print("fake harness: crashing on purpose", file=sys.stderr)
        return 3
    if a.hang:
        while True:
            time.sleep(1)
    rnd = random.Random(f"fake/{case['case']}")
    base = {v["name"]: 0.02 * (1 + 0.01 * i) for i, v in enumerate(case["variants"])}
    t_start = time.perf_counter()

    def launch_batch(v, L):
        if a.sleep:
            time.sleep(a.sleep)
        drift = 1 + 0.02 * (time.perf_counter() - t_start)
        return L * base[v] * drift * (1 + rnd.gauss(0, 0.002)), 0.003 * L

    def check(v):
        ok = not v.startswith("stripped")
        return ok, {"d_hash": "fake", "mismatches": 0 if ok else 7}

    w = RecordWriter(a.records)
    rec = run_case(job, case, launch_batch, check, w, gpu_uuid="GPU-fake",
                   launch={"grid": [1, 1, 1], "block": [32, 1, 1], "cluster": [1, 1, 1], "smem": 0},
                   extra={"fake": True})
    return exit_code(rec)


if __name__ == "__main__":
    sys.exit(fake_main())
