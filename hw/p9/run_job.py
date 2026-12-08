#!/usr/bin/env python3
"""P9 job entry point on the GPU worker (hw/p9/README.md sections 2 and 3). Stdlib only.

    python3 -m hw.p9.run_job --job job.json --out out          # from the bundle root
    python3 -m hw.p9.run_job --job job.json --out OUT --fake   # no GPU: every case runs the fake
                                                               # harness of hw/p9/rounds.py

1. Checks the sha256 of every bundle file against bundle.json (written by hw/p9/bundle.py); on a
   mismatch no case runs (each gets a failed `case` record).
2. envlog.EnvLog: out/env.json (start) and the out/smi.csv sampler.
3. Each case in its own child process, cwd = the bundle root (this parent never touches CUDA), with
   the case's `case_timeout_s` as a watchdog (the child's process group is killed). When the job
   sets defaults.job_budget_s, the watchdog is cut to what is left of it, and so is the case's
   time budget (minus RESERVE_S; gemm: in the spec, Python wrappers: --time-budget-s), so that a
   case started late still stops cleanly after a whole round; a case is not started with less than
   MIN_CASE_S left:
     gemm      bin/gemm_time_<config> --spec out/specs/<n>.spec --records TMP
               (the spec file by hw.p9.gemm_spec.write_spec(case, job, path), README section 4)
     triton    python3 -m hw.p9.time_triton   --job JOB --case CASE --records TMP
     tilelang  python3 -m hw.p9.time_tilelang --job JOB --case CASE --records TMP
     fig2      python3 -m hw.p9.time_fig2     --job JOB --case CASE --records TMP
   The child is started with cwd = the bundle root (the gemm spec keeps the job's relative cubin
   paths; the timer resolves them against its cwd). Exit code 2 (an exact check failed) is not a
   crash: the child's records are complete. After a watchdog kill the records the child flushed
   (at round boundaries) are kept and a failed `case` record is added.
   The child's records are appended to out/records.jsonl after it ends, followed by one `window`
   record from this parent, {"rec": "window", "job", "case", "start_utc", "end_utc"} (ISO-8601 UTC
   around the child run; equal for a case that was not run), the case's wall-clock window for
   averaging out/smi.csv (lines that are not JSON
   objects are counted and dropped). A child that crashes or is killed without writing a `case`
   record gets one from here (ok false, error, stopped_by "timeout" or "crash").
4. envlog stop (sampler stopped and flushed; env.json end), out/run_job.json: per case its command,
   exit code, seconds, record counts and the tails of its stdout and stderr (rewritten after every
   case, so a job killed from outside still leaves it).
Exit status 0 whenever the job ran to its end, whatever the cases did.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hw.p9 import envlog, rounds  # noqa: E402

MODULES = {"triton": "hw.p9.time_triton", "tilelang": "hw.p9.time_tilelang", "fig2": "hw.p9.time_fig2"}
TAIL = 3000
MIN_CASE_S = 10.0       # a case is not started with less job budget left than this
RESERVE_S = 8.0         # setup, warm-up and checks of a case whose time budget is shortened


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_bundle(root: str) -> dict:
    """{"checked", "bad": [...]} against bundle.json's files (absent bundle.json: nothing checked)."""
    path = os.path.join(root, "bundle.json")
    if not os.path.isfile(path):
        return {"checked": 0, "bad": [], "note": "no bundle.json"}
    with open(path) as f:
        files = json.load(f).get("files", {})
    bad = []
    for rel, want in sorted(files.items()):
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            bad.append(f"{rel}: missing")
        elif sha256(p) != want:
            bad.append(f"{rel}: sha256 differs")
    return {"checked": len(files), "bad": bad}


def tail(x) -> str:
    x = x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
    return x[-TAIL:]


def read_records(path: str) -> tuple[list[dict], int]:
    recs, bad = [], 0
    if not os.path.isfile(path):
        return recs, bad
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(r, dict):
                recs.append(r)
            else:
                bad += 1
    return recs, bad


def child_command(job: dict, case: dict, job_path: str, records: str, spec_path: str, root: str,
                  fake: bool, fake_args: list[str], time_budget_s: float | None = None) -> list[str]:
    """The child's argv. time_budget_s (not None): a shortened time budget for this case (the job
    budget is running out): in the gemm spec, or --time-budget-s for the Python wrappers."""
    h = case.get("harness")
    tb = [] if time_budget_s is None else ["--time-budget-s", f"{time_budget_s:.3f}"]
    if h == "gemm":
        from hw.p9 import gemm_spec   # agent A's module (README section 4)
        gemm_spec.write_spec(case if time_budget_s is None else dict(case, time_budget_s=round(time_budget_s, 3)),
                             job, spec_path)
        if not fake:
            binary = os.path.join(root, case["harness_args"]["binary"])
            if os.path.isfile(binary) and not os.access(binary, os.X_OK):
                os.chmod(binary, os.stat(binary).st_mode | 0o111)
            return [binary, "--spec", spec_path, "--records", records]
    elif h not in MODULES:
        raise ValueError(f"unknown harness {h!r}")
    if fake:
        return [sys.executable, "-m", "hw.p9.rounds", "--fake", "--job", job_path, "--case", case["case"],
                "--records", records] + tb + list(fake_args)
    return [sys.executable, "-m", MODULES[h], "--job", job_path, "--case", case["case"], "--records", records] + tb


def run_child(cmd: list[str], cwd: str, timeout: float) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = cwd + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    try:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                             start_new_session=True)
    except OSError as e:
        return {"exit": None, "timed_out": False, "seconds": 0.0, "stdout_tail": "",
                "stderr_tail": f"could not start: {type(e).__name__}: {e}"}
    try:
        out, err = p.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            p.kill()
        out, err = p.communicate()
        timed_out = True
    return {"exit": p.returncode, "timed_out": timed_out, "seconds": round(time.time() - t0, 3),
            "stdout_tail": tail(out), "stderr_tail": tail(err)}


def synth_case(job: dict, case: dict, recs: list[dict], run: dict, gpu_uuid, error: str) -> dict:
    batches = [r for r in recs if r.get("rec") == "batch" and not r.get("primer")]
    rounds_done = max((int(r.get("round", 0)) for r in batches), default=0)
    uuid = next((r.get("gpu_uuid") for r in recs if r.get("gpu_uuid")), None) or gpu_uuid
    return rounds.case_record(job, case, rounds_done=rounds_done,
                              stopped_by="timeout" if run.get("timed_out") else "crash",
                              elapsed_s=run.get("seconds", 0.0), launch=None,
                              variants=[v["name"] for v in case.get("variants", [])], ok=False, error=error,
                              gpu_uuid=uuid, extra={"written_by": "run_job"})


def append(path: str, recs: list[dict]) -> None:
    with open(path, "a") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default="job.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cases", default="", help="comma-separated subset of case names")
    ap.add_argument("--fake", action="store_true", help="run every case with rounds.py's fake harness (no GPU)")
    ap.add_argument("--fake-arg", action="append", default=[], help="extra argument for the fake harness")
    ap.add_argument("--no-env", action="store_true", help="no env.json snapshots and no sampler")
    ap.add_argument("--smi", default="nvidia-smi", help="the nvidia-smi executable (tests)")
    args = ap.parse_args(argv)
    t_start = time.time()
    job_path = os.path.abspath(args.job)
    root = os.path.dirname(job_path)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "specs"), exist_ok=True)
    with open(job_path) as f:
        job = json.load(f)
    records_path = os.path.join(out, "records.jsonl")
    state = {"job": job.get("job"), "schema": job.get("schema"), "gpu": job.get("gpu"), "fake": args.fake,
             "started_utc": envlog.utc(), "cases": []}

    def write_state():
        state["elapsed_s"] = round(time.time() - t_start, 2)
        p = os.path.join(out, "run_job.json")
        with open(p + ".tmp", "w") as f:
            json.dump(state, f, indent=1)
        os.replace(p + ".tmp", p)

    state["bundle_check"] = verify_bundle(root)
    write_state()
    log = None
    if not args.no_env:
        log = envlog.EnvLog(out, job.get("job"), smi=args.smi)
        log.start()
    gpu_uuid = log.env.get("uuid") if log else None
    wanted = [c for c in args.cases.split(",") if c]
    cases = [c for c in job.get("cases", []) if not wanted or c.get("case") in wanted]
    budget = (job.get("defaults") or {}).get("job_budget_s")
    try:
        for i, case in enumerate(cases):
            name = case.get("case")
            p = rounds.case_params(job, case)
            item = {"case": name, "harness": case.get("harness"), "index": i}
            state["cases"].append(item)
            tmp = os.path.join(out, f".case{i}.jsonl")
            if os.path.exists(tmp):
                os.remove(tmp)
            spec_path = os.path.join(out, "specs", f"{i}.spec")
            timeout = float(p["case_timeout_s"])
            left = None if budget is None else float(budget) - (time.time() - t_start)
            if left is not None:
                timeout = min(timeout, left)
            error = None
            if state["bundle_check"]["bad"]:
                error = f"not run: bundle file check failed: {state['bundle_check']['bad'][:5]}"
            elif left is not None and left < MIN_CASE_S:
                error = f"not run: job budget {budget} s spent ({time.time() - t_start:.0f} s)"
            run = {"exit": None, "timed_out": False, "seconds": 0.0}
            start_utc = None
            tb = None    # the job budget is running out: a shorter time budget, so the case still ends cleanly
            if left is not None and float(p["time_budget_s"]) > left - RESERVE_S:
                tb = max(1.0, left - RESERVE_S)
                item["time_budget_s_shortened"] = round(tb, 1)
            if error is None:
                try:
                    cmd = child_command(job, case, job_path, tmp, spec_path, root, args.fake, args.fake_arg, tb)
                except Exception as e:  # noqa: BLE001  (bad case, or gemm_spec failed)
                    error = f"not run: {type(e).__name__}: {e}"
            if error is None:
                item["cmd"] = [os.path.relpath(x, root) if os.path.isabs(x) and x.startswith(root) else x
                               for x in cmd]
                item["watchdog_s"] = round(timeout, 1)
                print(f"== case {i + 1}/{len(cases)} {name}: {' '.join(item['cmd'])}", flush=True)
                start_utc = envlog.utc()
                run = run_child(cmd, root, timeout)
                item.update(run)
            end_utc = envlog.utc()
            start_utc = start_utc or end_utc
            recs, bad = read_records(tmp)
            mine = [r for r in recs if r.get("case") in (None, name)]
            foreign, recs = len(recs) - len(mine), mine
            has_case = any(r.get("rec") == "case" for r in recs)
            if not has_case:
                if error is None:
                    last = (run.get("stderr_tail") or "").strip().splitlines()
                    error = (f"watchdog: killed after {run['seconds']:.0f} s" if run.get("timed_out") else
                             f"the harness exited with code {run.get('exit')} without a case record"
                             + (f": {last[-1]}" if last else ""))
                recs.append(synth_case(job, case, recs, run, gpu_uuid, error))
            for r in recs:   # records a harness wrote without the job name get it
                r.setdefault("job", job.get("job"))
            recs.append({"rec": "window", "job": job.get("job"), "case": name, "start_utc": start_utc,
                         "end_utc": end_utc})
            append(records_path, recs)
            counts: dict = {}
            for r in recs:
                counts[r.get("rec")] = counts.get(r.get("rec"), 0) + 1
            cr = next((r for r in reversed(recs) if r.get("rec") == "case"), {})
            item.update(records=counts, bad_lines=bad, foreign_records=foreign,
                        case_record_by="child" if has_case else "run_job", ok=cr.get("ok"), error=cr.get("error"),
                        stopped_by=cr.get("stopped_by"), rounds_done=cr.get("rounds_done"))
            if os.path.exists(tmp):
                os.remove(tmp)
            print(f"   ok {cr.get('ok')} rounds {cr.get('rounds_done')} ({cr.get('stopped_by')}) "
                  f"{item.get('seconds', 0)} s exit {item.get('exit')} {cr.get('error') or ''}", flush=True)
            write_state()
    finally:
        if log is not None:
            log.stop()
            state["env_errors"] = log.env.get("errors", [])
        state["ended_utc"] = envlog.utc()
        state["summary"] = {"cases": len(state["cases"]), "ok": sum(1 for c in state["cases"] if c.get("ok")),
                            "timed_out": sum(1 for c in state["cases"] if c.get("timed_out"))}
        write_state()
    print(json.dumps({"job": job.get("job"), **state["summary"], "elapsed_s": state["elapsed_s"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
