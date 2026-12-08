"""Generic Runpod serverless handler for TMA-Litmus (built once into the worker image).

The handler never contains test logic. Each job ships a small tar.gz bundle (cubins + the
runner + a config); the handler unpacks it, runs the given command in a killable subprocess
with a timeout, and returns the files the command wrote under out/ plus GPU metadata.

Job input:
    {"mode": "info"}                       -> GPU / driver metadata only
    {"mode": "run",
     "bundle_b64": "<base64 tar.gz>",
     "cmd": ["python3", "-m", "runner.run", "--config", "configs/x.json", "--out", "out"],
     "timeout_s": 300}
"""
from __future__ import annotations

import base64
import gzip
import io
import os
import pathlib
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

HANDLER_VERSION = "1"
MAX_TIMEOUT_S = 3000
MAX_RETURN_BYTES = 8 * 1024 * 1024
TAIL = 4000
# Never return the worker's whole environment: it can hold Runpod credentials.
SAFE_ENV = ("RUNPOD_POD_ID", "RUNPOD_DC_ID", "RUNPOD_ENDPOINT_ID", "RUNPOD_GPU_COUNT", "RUNPOD_POD_HOSTNAME")
GPU_FIELDS = (
    "name,uuid,driver_version,pci.bus_id,compute_cap,clocks.sm,clocks.max.sm,clocks.mem,"
    "temperature.gpu,power.draw,memory.used,utilization.gpu"
)


def _sh(cmd: list[str], timeout: float = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as e:  # nvidia-smi missing or hung: report, don't fail the job
        return f"<{type(e).__name__}: {e}>"


def gpu_meta() -> dict:
    keys = GPU_FIELDS.split(",")
    rows = [dict(zip(keys, (v.strip() for v in line.split(","))))
            for line in _sh(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"]).splitlines()
            if line.count(",") == len(keys) - 1]
    cuda_line = next((l for l in _sh(["nvidia-smi", "-q"]).splitlines() if "CUDA Version" in l), "")
    return {
        "gpus": rows,
        "cuda_driver_version": cuda_line.split(":", 1)[-1].strip() if cuda_line else None,
        "compute_apps": _sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]),
    }


def meta() -> dict:
    return {
        "handler_version": HANDLER_VERSION,
        "host": platform.node(),
        "python": sys.version.split()[0],
        "env": {k: os.environ[k] for k in SAFE_ENV if k in os.environ},
        "gpu": gpu_meta(),
    }


def collect(out_dir: pathlib.Path) -> dict:
    """Return files under out/ as text (or gzip+base64 when large/binary), capped in total."""
    files, total = {}, 0
    for p in sorted(out_dir.rglob("*")) if out_dir.exists() else []:
        if not p.is_file():
            continue
        raw = p.read_bytes()
        rel = str(p.relative_to(out_dir))
        if total + len(raw) <= MAX_RETURN_BYTES:
            try:
                files[rel] = {"text": raw.decode()}
                total += len(raw)
                continue
            except UnicodeDecodeError:
                pass
        packed = base64.b64encode(gzip.compress(raw)).decode()
        if total + len(packed) > MAX_RETURN_BYTES:
            files[rel] = {"omitted_bytes": len(raw)}
            continue
        files[rel] = {"gzip_b64": packed}
        total += len(packed)
    return files


def run_job(inp: dict) -> dict:
    work = pathlib.Path(tempfile.mkdtemp(prefix="tl_"))
    try:
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(inp["bundle_b64"])), mode="r:gz") as tf:
            tf.extractall(work, filter="data")
        cmd = list(inp["cmd"])
        timeout = min(float(inp.get("timeout_s", 300)), MAX_TIMEOUT_S)
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)  # kill the whole group: a hung kernel must not pin the worker
            out, err = proc.communicate()
            timed_out = True
        return {
            "exit_code": proc.returncode,
            "timed_out": timed_out,
            "duration_s": round(time.time() - t0, 3),
            "stdout_tail": out[-TAIL:],
            "stderr_tail": err[-TAIL:],
            "files": collect(work / inp.get("out_dir", "out")),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    mode = inp.get("mode", "run")
    before = meta()
    if mode == "info":
        return {"meta": before}
    if mode != "run":
        return {"error": f"unknown mode {mode!r}", "meta": before}
    result = run_job(inp)
    result["meta"] = before
    result["gpu_after"] = gpu_meta()["gpus"]
    return result


if __name__ == "__main__":
    import runpod  # only needed on the worker

    runpod.serverless.start({"handler": handler})
