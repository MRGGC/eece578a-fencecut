#!/usr/bin/env python3
"""P9 job environment (hw/p9/README.md section 3): out/env.json and the out/smi.csv sampler. Stdlib only.

    log = EnvLog(out_dir, job_name); log.start()   # env.json "start" + the sampler, before the first case
    ...cases...
    log.stop()                                       # sampler stopped and flushed, env.json "end"

env.json = {"job", "start": SNAP, "end": SNAP, "sampler": {...}, "errors": [...]} with
SNAP = {"utc", "gpus": [nvidia-smi --query-gpu rows: name, uuid, driver_version, pci.bus_id,
clocks.max.sm, clocks.max.mem, clocks.sm, clocks.mem, memory.used, memory.total, temperature.gpu,
power.draw], "compute_apps": [--query-compute-apps rows: pid, process_name, used_memory],
"device": the driver's view of device 0 (name, uuid, cc, sm_count, the CLOCK_RATE and
MEMORY_CLOCK_RATE attributes, driver version), read by a short child process (`python3 -c PROBE`),
so that the job's parent process never touches CUDA}. The top level repeats, from the start
snapshot, the keys the analysis reads: gpu_uuid (also as uuid), name, sm_count, driver,
max_sm_clock_mhz and max_mem_clock_mhz (nvidia-smi clocks.max.*).

The sampler is `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,
clocks_throttle_reasons.active --format=csv -lms 500` with stdout to out/smi.csv; stop() sends
SIGTERM (nvidia-smi flushes and exits 0 on it), then SIGKILL after 5 s. A missing or failing
nvidia-smi is recorded in env.json ("errors", "sampler"), never raised.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

SMI_FIELDS = ("name,uuid,driver_version,pci.bus_id,clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem,"
              "memory.used,memory.total,temperature.gpu,power.draw")
APP_FIELDS = "pid,process_name,used_memory"
SAMPLER_CMD = ["nvidia-smi",
               "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active",
               "--format=csv", "-lms", "500"]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _smi(args: list[str], smi: str = "nvidia-smi", timeout: float = 30.0) -> tuple[list[list[str]] | None, str | None]:
    """(csv rows, error) of `nvidia-smi ARGS --format=csv,noheader,nounits`."""
    try:
        p = subprocess.run([smi] + args + ["--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"{smi} {' '.join(args)}: {type(e).__name__}: {e}"
    if p.returncode != 0:
        return None, f"{smi} {' '.join(args)}: exit {p.returncode}: {(p.stdout + p.stderr).strip()[:500]}"
    rows = [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]
    return rows, None


PROBE = r"""
import ctypes, json, sys
from ctypes import byref, c_int, c_char
out = {}
try:
    lib = ctypes.CDLL("libcuda.so.1")
    def ck(r, w):
        if r != 0:
            raise RuntimeError(f"{w}: CUresult {r}")
    ck(lib.cuInit(0), "cuInit")
    d = c_int()
    ck(lib.cuDeviceGet(byref(d), 0), "cuDeviceGet")
    def attr(a):
        v = c_int()
        ck(lib.cuDeviceGetAttribute(byref(v), a, d), f"attr {a}")
        return v.value
    name = ctypes.create_string_buffer(256)
    ck(lib.cuDeviceGetName(name, 256, d), "cuDeviceGetName")
    u = (c_char * 16)()
    f = getattr(lib, "cuDeviceGetUuid_v2", None) or lib.cuDeviceGetUuid
    ck(f(u, d), "cuDeviceGetUuid")
    h = bytes(u).hex()
    drv = c_int()
    ck(lib.cuDriverGetVersion(byref(drv)), "cuDriverGetVersion")
    n = c_int()
    ck(lib.cuDeviceGetCount(byref(n)), "cuDeviceGetCount")
    out = {"name": name.value.decode(), "uuid": f"GPU-{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}",
           "cc": [attr(75), attr(76)], "sm_count": attr(16), "clock_rate_khz": attr(13),
           "mem_clock_rate_khz": attr(36), "cuda_driver_version": drv.value, "device_count": n.value}
except Exception as e:
    out = {"error": f"{type(e).__name__}: {e}"}
print(json.dumps(out))
"""


def probe_device(timeout: float = 60.0) -> dict:
    """The driver's view of device 0, from a child process (the caller never loads libcuda)."""
    try:
        p = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else \
            {"error": f"probe exit {p.returncode}: {p.stderr.strip()[-500:]}"}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"error": f"probe: {type(e).__name__}: {e}"}


def snapshot(smi: str = "nvidia-smi", probe: bool = True) -> dict:
    snap: dict = {"utc": utc(), "errors": []}
    rows, err = _smi([f"--query-gpu={SMI_FIELDS}"], smi)
    if err:
        snap["errors"].append(err)
    keys = SMI_FIELDS.split(",")
    snap["gpus"] = [dict(zip(keys, r)) for r in rows or []]
    rows, err = _smi([f"--query-compute-apps={APP_FIELDS}"], smi)
    if err:
        snap["errors"].append(err)
    snap["compute_apps"] = [dict(zip(APP_FIELDS.split(","), r)) for r in rows or []]
    if probe:
        snap["device"] = probe_device()
        if "error" in snap["device"]:
            snap["errors"].append(f"device probe: {snap['device']['error']}")
    return snap


class Sampler:
    """The background nvidia-smi sampler writing `path` (README section 3, D11)."""

    def __init__(self, path: str, cmd: list[str] | None = None):
        self.path, self.cmd = path, list(cmd or SAMPLER_CMD)
        self.proc = None
        self.file = None
        self.info: dict = {"cmd": " ".join(self.cmd), "file": os.path.basename(path)}

    def start(self) -> dict:
        try:
            self.file = open(self.path, "wb")
            self.proc = subprocess.Popen(self.cmd, stdout=self.file, stderr=subprocess.PIPE,
                                         start_new_session=True)
            self.info["started_utc"] = utc()
        except OSError as e:
            self.info["error"] = f"{type(e).__name__}: {e}"
            self.proc = None
            if self.file is not None:
                self.file.close()
                self.file = None
        return self.info

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace_s: float = 5.0) -> dict:
        if self.proc is None:
            return self.info
        early = self.proc.poll()
        if early is not None:
            self.info["exited_early"] = early
        else:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                self.info["killed"] = True
            except OSError:
                pass
        err = self.proc.stderr.read().decode(errors="replace") if self.proc.stderr else ""
        if self.proc.stderr:
            self.proc.stderr.close()
        if err.strip():
            self.info["stderr_tail"] = err[-2000:]
        self.info["exit"] = self.proc.returncode
        self.info["stopped_utc"] = utc()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.file.close()
            self.file = None
        try:
            with open(self.path, "rb") as f:
                self.info["lines"] = sum(1 for _ in f)
        except OSError:
            pass
        self.proc = None
        return self.info


class EnvLog:
    def __init__(self, out_dir: str, job: str, smi: str = "nvidia-smi", sampler_cmd: list[str] | None = None,
                 probe: bool = True):
        self.out, self.job, self.smi, self.probe = out_dir, job, smi, probe
        cmd = list(sampler_cmd or SAMPLER_CMD)
        if smi != "nvidia-smi" and cmd and cmd[0] == "nvidia-smi":
            cmd[0] = smi
        self.sampler = Sampler(os.path.join(out_dir, "smi.csv"), cmd)
        self.env: dict = {"job": job, "errors": []}

    def write(self) -> None:
        path = os.path.join(self.out, "env.json")
        with open(path + ".tmp", "w") as f:
            json.dump(self.env, f, indent=1)
        os.replace(path + ".tmp", path)

    def start(self) -> dict:
        os.makedirs(self.out, exist_ok=True)
        s = snapshot(self.smi, self.probe)
        self.env["start"] = s
        self.env["errors"] += [f"start: {e}" for e in s["errors"]]
        g = (s["gpus"] or [{}])[0]
        d = s.get("device") or {}
        uuid = g.get("uuid") or d.get("uuid")
        self.env.update({"name": g.get("name") or d.get("name"), "gpu_uuid": uuid, "uuid": uuid,
                         "sm_count": d.get("sm_count"), "driver": g.get("driver_version"),
                         "cuda_driver_version": d.get("cuda_driver_version"),
                         "max_sm_clock_mhz": g.get("clocks.max.sm"), "max_mem_clock_mhz": g.get("clocks.max.mem"),
                         "gpu_count": len(s["gpus"]) or d.get("device_count")})
        self.env["sampler"] = self.sampler.start()
        if "error" in self.env["sampler"]:
            self.env["errors"].append(f"sampler: {self.env['sampler']['error']}")
        self.write()
        return self.env

    def stop(self) -> dict:
        self.env["sampler"] = self.sampler.stop()
        if self.env["sampler"].get("exited_early") is not None:
            self.env["errors"].append(f"sampler exited early ({self.env['sampler']['exited_early']}): "
                                      f"{self.env['sampler'].get('stderr_tail', '')[:300]}")
        s = snapshot(self.smi, probe=False)
        self.env["end"] = s
        self.env["errors"] += [f"end: {e}" for e in s["errors"]]
        g0 = (self.env.get("start", {}).get("gpus") or [{}])[0]
        g1 = (s["gpus"] or [{}])[0]
        if g0.get("uuid") and g1.get("uuid") and g0["uuid"] != g1["uuid"]:
            self.env["errors"].append(f"the GPU changed during the job: {g0['uuid']} -> {g1['uuid']}")
        self.write()
        return self.env


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        print(json.dumps(probe_device()))
    else:
        out = sys.argv[1] if len(sys.argv) > 1 else "out"
        log = EnvLog(out, "envlog-selftest")
        log.start()
        time.sleep(2)
        print(json.dumps(log.stop(), indent=1))
