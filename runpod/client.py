#!/usr/bin/env python3
"""Run a job on a Runpod serverless GPU (H100 or B200) and keep a ledger of what it cost.

A job is a directory (the bundle) plus a command. The worker unpacks the bundle, runs the
command in it, and sends back every file the command wrote under out/.

    python3 runpod/client.py health --gpu h100
    python3 runpod/client.py run --gpu h100 --bundle build/jobs/smoke --timeout 60 -- python3 smoke.py
    python3 runpod/client.py collect          # finish jobs whose results were not fetched
    python3 runpod/client.py spent

Every submission and completion is appended to $RUNPOD_LEDGER, else results/ledger.jsonl. A job is refused if the
money already spent, plus the jobs still running, plus this job's worst case would pass the cap
in runpod/budget.json; a job whose worst case is above `confirm_above_usd` needs --yes.
Results are saved to results/raw/runpod/<job id>.json and its files to results/raw/runpod/<job id>/.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import os
import pathlib
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = ROOT / "runpod"
LEDGER = pathlib.Path(os.environ.get("RUNPOD_LEDGER") or ROOT / "results" / "ledger.jsonl")
RAW = ROOT / "results" / "raw" / "runpod"
API = "https://api.runpod.ai/v2"

COLD_START_S = 60       # worst-case cold start we budget for
IDLE_S = 5              # the endpoint keeps a worker this long after a job
FINISHED = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text())


def endpoint(gpu: str) -> dict:
    endpoints = load("endpoints.json")
    if gpu not in ("h100", "b200"):
        sys.exit(f"unknown gpu {gpu!r}: use h100 or b200")
    return endpoints[gpu]


def api(method: str, path: str, body: dict | None = None) -> dict:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set")
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(3):
        request = urllib.request.Request(API + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            if err.code < 500 or attempt == 2:
                sys.exit(f"{method} {path}: HTTP {err.code} {err.read()[:300]!r}")
        except urllib.error.URLError:
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


# ---- ledger and budget

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def log(event: str, **fields) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"event": event, "utc": now(), **fields}) + "\n")


def pending() -> list[dict]:
    lines = ledger()
    done = {line["job_id"] for line in lines if line["event"] == "done"}
    return [line for line in lines if line["event"] == "submit" and line["job_id"] not in done]


def spent() -> float:
    return sum(line["cost_usd"] for line in ledger() if line["event"] == "done")


def worst_case_usd(timeout_s: float, gpu: str) -> float:
    return (timeout_s + COLD_START_S + IDLE_S) * endpoint(gpu)["usd_per_s"]


def check_budget(estimate: float, yes: bool) -> None:
    budget = load("budget.json")
    so_far, in_flight = spent(), sum(line["worst_case_usd"] for line in pending())
    total = so_far + in_flight + estimate
    print(f"budget: spent ${so_far:.3f} + running <= ${in_flight:.3f} + this job <= ${estimate:.3f}"
          f" = ${total:.3f} of ${budget['cap_usd']:.2f}")
    if total > budget["cap_usd"]:
        sys.exit("refused: this would pass the cap in runpod/budget.json")
    if estimate > budget["confirm_above_usd"] and not yes:
        sys.exit(f"refused: this job may cost more than ${budget['confirm_above_usd']:.2f}; rerun with --yes")


# ---- jobs

def pack(bundle: pathlib.Path) -> bytes:
    """tar.gz of the bundle directory, with fixed owners and times so equal inputs give equal bytes."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for path in sorted(bundle.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                info = tar.gettarinfo(path, str(path.relative_to(bundle)))
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with path.open("rb") as f:
                    tar.addfile(info, f)
    return buf.getvalue()


def submit(gpu: str, job_input: dict, timeout_s: float, note: str) -> dict:
    ep = endpoint(gpu)
    limit = load("endpoints.json")["endpoint_timeout_s"]
    policy = {"executionTimeout": int(min(timeout_s + 120, limit) * 1000)}
    reply = api("POST", f"/{ep['endpoint_id']}/run", {"input": job_input, "policy": policy})
    sub = {"job_id": reply["id"], "gpu": gpu, "endpoint_id": ep["endpoint_id"], "note": note,
           "timeout_s": timeout_s, "worst_case_usd": round(worst_case_usd(timeout_s, gpu), 5)}
    log("submit", **sub)
    print(f"submitted {sub['job_id']} to {gpu}")
    return sub


def wait(sub: dict, max_wait_s: float) -> dict | None:
    start, delay = time.time(), 2.0
    while True:
        status = api("GET", f"/{sub['endpoint_id']}/status/{sub['job_id']}")
        if status.get("status") in FINISHED:
            return status
        if time.time() - start > max_wait_s:
            print(f"{sub['job_id']} still {status.get('status')}; fetch it later with: "
                  "python3 runpod/client.py collect", file=sys.stderr)
            return None
        print(f"  {status.get('status')} after {time.time() - start:.0f} s", file=sys.stderr)
        time.sleep(delay)
        delay = min(delay * 1.5, 15)


def finish(sub: dict, status: dict) -> pathlib.Path:
    """Save the job's result and files, and log what it cost."""
    seconds = (status.get("delayTime", 0) + status.get("executionTime", 0)) / 1000 + IDLE_S
    cost = round(seconds * endpoint(sub["gpu"])["usd_per_s"], 5)
    RAW.mkdir(parents=True, exist_ok=True)
    saved = RAW / f"{sub['job_id']}.json"
    saved.write_text(json.dumps({"submission": sub, "status": status, "cost_usd": cost}, indent=1))
    output = status.get("output") or {}
    for name, content in (output.get("files") or {}).items():
        path = RAW / sub["job_id"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if "text" in content:
            path.write_text(content["text"])
        elif "gzip_b64" in content:
            path.write_bytes(gzip.decompress(base64.b64decode(content["gzip_b64"])))
    log("done", job_id=sub["job_id"], status=status.get("status"), cost_usd=cost,
        delay_s=status.get("delayTime", 0) / 1000, exec_s=status.get("executionTime", 0) / 1000)
    print(f"{sub['job_id']}: {status.get('status')}, ~${cost:.4f}, saved {saved.relative_to(ROOT)}")
    if output.get("exit_code"):
        print("exit code", output["exit_code"], "\n", output.get("stderr_tail", "")[-1500:])
    return saved


# ---- commands

def cmd_health(args) -> None:
    print(json.dumps(api("GET", f"/{endpoint(args.gpu)['endpoint_id']}/health"), indent=1))


def cmd_run(args) -> None:
    if not args.command:
        sys.exit("give the command to run after --")
    bundle = pack(pathlib.Path(args.bundle))
    check_budget(worst_case_usd(args.timeout, args.gpu), args.yes)
    job_input = {"mode": "run", "bundle_b64": base64.b64encode(bundle).decode(),
                 "cmd": args.command, "timeout_s": args.timeout}
    sub = submit(args.gpu, job_input, args.timeout, args.note or " ".join(args.command))
    status = wait(sub, args.max_wait)
    if status is not None:
        finish(sub, status)


def cmd_collect(args) -> None:
    for sub in pending():
        status = wait(sub, args.max_wait)
        if status is not None:
            finish(sub, status)


def cmd_spent(args) -> None:
    print(f"spent ${spent():.4f} of ${load('budget.json')['cap_usd']:.2f};"
          f" {len(pending())} job(s) not collected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command_name", required=True)

    health = commands.add_parser("health", help="worker and queue counts of an endpoint")
    health.add_argument("--gpu", required=True)
    health.set_defaults(func=cmd_health)

    run = commands.add_parser("run", help="run a command on a bundle directory")
    run.add_argument("--gpu", required=True)
    run.add_argument("--bundle", required=True, help="directory shipped to the worker")
    run.add_argument("--timeout", type=float, default=120, help="seconds the command may run")
    run.add_argument("--max-wait", type=float, default=900, help="seconds to wait for the result")
    run.add_argument("--note", help="what this job is, for the ledger")
    run.add_argument("--yes", action="store_true", help="accept a job that may cost above the confirm limit")
    run.add_argument("command", nargs=argparse.REMAINDER)
    run.set_defaults(func=cmd_run)

    collect = commands.add_parser("collect", help="fetch the results of jobs not yet collected")
    collect.add_argument("--max-wait", type=float, default=900)
    collect.set_defaults(func=cmd_collect)

    commands.add_parser("spent", help="money spent so far").set_defaults(func=cmd_spent)

    args = parser.parse_args()
    if getattr(args, "command", None) and args.command[0] == "--":
        args.command = args.command[1:]
    args.func(args)


if __name__ == "__main__":
    main()
