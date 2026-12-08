#!/usr/bin/env python3
"""P9 timing of one Triton case (hw/p9/README.md section 1) with P7's launcher (hw/triton/run.py).

    python3 -m hw.p9.time_triton --job job.json --case CASE --records out/case.jsonl

Run from the bundle root (run_job.py does, in a child process of its own). Stdlib only plus libcuda.

Job fields of a triton case (README section 2):
  shape         the shape tuple of the P7 Triton manifest: the values of the manifest shape's "args"
                in their order, e.g. attention [Z, H, N_CTX] = [1, 8, 1024], matmul [M, N, K]
  harness_args  {"lib":   "lib/triton"           directory with P7's run.py, trdrv.py, trlayout.py,
                                                  trspec.py, trref.py (copies of hw/triton/),
                 "launch": "launch/triton/<kernel>.json"
                                                  the P7 part manifest's entry of the kernel (meta,
                                                  entry_header, reqntid, shapes), as hw/p9/bundle.py
                                                  copies it from launch_ref,
                 "kernel": "attn_fwd.sm_90a"      its key in that manifest,
                 "shape_name": "1x8x1024"          the manifest shape (optional: else the shape
                                                  whose args equal `shape`),
                 "launch_ref": {...}}              where it came from (recorded only)

Setup, reusing run.py unchanged: run.Kernel loads every variant's cubin as its own module (the
baseline under run.py's name "original"; `aa` names the same file and gets a second module), checks
every cubin's parameter table against the PTX entry; run.Shape allocates the buffers, encodes the
tensor maps and packs the parameters once (all variants share them); the echo kernel checks the
packed bytes on the GPU; the inputs are trref.make_inputs(plan, data_seed). The baseline is launched
once for the golden output and checked against trref's sampled reference.

check(v): run.Shape.launch (outputs prefilled with 0xFF, one launch), output bytes compared with the
golden (bit-exact, as P7): detail = d_hash, golden hash, differing chunks, reference and sentinel
counts. Batches: rounds.EventBatch on the shape's stream (cuLaunchKernel with the packed params).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hw.p9 import rounds  # noqa: E402

BASE_KEY = "original"   # run.py's name for the reference variant


def variant_keys(case: dict) -> dict:
    """P9 variant name -> run.py variant key: the baseline is run.py's "original"."""
    base = case.get("baseline", "shipped")
    keys = {}
    for v in case["variants"]:
        if v.get("builtin"):
            raise ValueError(f"variant {v['name']}: builtin variants exist only for gemm cases")
        if v["name"] == BASE_KEY and v["name"] != base:
            raise ValueError(f"variant name {BASE_KEY!r} is reserved for the baseline")
        keys[v["name"]] = BASE_KEY if v["name"] == base else v["name"]
    if base not in keys:
        raise ValueError(f"the baseline {base!r} is not a variant of the case")
    return keys


def pick_shape(entry: dict, shape: list, name: str | None) -> dict:
    for s in entry["shapes"]:
        if name is not None and s["name"] == name:
            return s
        if name is None and list(s["args"].values()) == list(shape):
            return s
    raise ValueError(f"no manifest shape {name or shape} (have {[s['name'] for s in entry['shapes']]})")


class Harness:
    def __init__(self, root: str, job: dict, case: dict, timeout: float, ctx: dict):
        ha = case["harness_args"]
        self.timeout = timeout
        run = rounds.load_module("p9_triton_run", os.path.join(root, ha.get("lib", "lib/triton"), "run.py"))
        self.run = run
        with open(os.path.join(root, ha["launch"])) as f:
            entry = json.load(f)
        shape = pick_shape(entry, case.get("shape") or [], ha.get("shape_name"))
        self.keys = variant_keys(case)
        entry = {k: v for k, v in entry.items() if k not in ("variants", "profile", "instrumented")}
        entry["variants"] = {self.keys[v["name"]]: {"cubin": os.path.join(root, v["cubin"])}
                             for v in case["variants"]}
        dev = run.trdrv.Device(0)
        info = dev.info()
        ctx["gpu_uuid"] = info["uuid"]
        ex = ctx["extra"]
        ex["device"] = {k: info.get(k) for k in ("name", "cc", "sm_count", "clock_khz", "cuda_driver_version")}
        ex["shape_name"] = shape["name"]
        if not rounds.arch_ok(case.get("arch", ""), info["cc"]):
            raise RuntimeError(f"wrong GPU: {info['name']} cc {info['cc']} for {case.get('arch')}")
        k = run.Kernel(dev, ha["kernel"], entry, False)
        if k.kparam_problems:
            raise RuntimeError(f"cubin parameter tables: {k.kparam_problems}")
        if k.load_errors:
            raise RuntimeError(f"module load: {k.load_errors}")
        ex["func_info"] = {v: k.func_info.get(key) for v, key in self.keys.items()}
        sh = run.Shape(k, shape, False)
        self.k, self.sh = k, sh
        plan = sh.plan
        ctx["launch"] = {"grid": list(plan["grid"]) + [1] * (3 - len(plan["grid"])), "block": [k.block, 1, 1],
                         "cluster": [1, 1, 1], "smem": k.smem}
        ex["tiles"] = plan["tiles"]
        echo = sh.echo(timeout)
        ex["echo"] = echo
        if not echo["ok"]:
            raise RuntimeError(f"the echo kernel read other parameter bytes than were packed: {echo}")
        self.inputs = run.trref.make_inputs(plan, int(case.get("data_seed", 0)))
        self.ref = run.trref.reference(plan, self.inputs, int(case.get("data_seed", 0)))
        sh.upload(self.inputs)
        outs, _, _ = sh.launch(BASE_KEY, timeout)
        self.golden = self.blob(outs)
        self.golden_sha = hashlib.sha256(self.golden).hexdigest()
        j = sh.judge(outs, self.ref)
        ex["golden"] = {"sha256": self.golden_sha, "reference_ok": j["ok"], "ref_err_over_tol": j["ref_err_over_tol"],
                        "ref_checked": j["ref_checked"], "sentinel_elements": j["sentinel_elements"]}
        self.eb = rounds.EventBatch(run.trdrv, dev, sh.stream)
        self.args = {v: self.eb.prepare(k.funcs[key], plan["grid"], k.block, k.smem, sh.params.array)
                     for v, key in self.keys.items()}

    def blob(self, outs: dict) -> bytes:
        return b"".join(outs[t] for t in self.sh.outputs)

    def launch_batch(self, v: str, L: int):
        return self.eb.run(self.args[v], L, v)

    def check(self, v: str):
        outs, _, _ = self.sh.launch(self.keys[v], self.timeout)
        blob = self.blob(outs)
        equal = blob == self.golden
        j = self.sh.judge(outs, self.ref)
        detail = {"d_hash": self.golden_sha if equal else hashlib.sha256(blob).hexdigest(),
                  "golden_hash": self.golden_sha, "reference_ok": j["ok"],
                  "sentinel_elements": j["sentinel_elements"]}
        if equal:
            detail["mismatches"] = 0
        else:
            d = self.run.diff_summary(blob, self.golden)
            detail["mismatches"] = d["differing_chunks"]   # 4 KiB chunks that differ
            detail["first_differing_bytes"] = d["first_differing_bytes"]
        return equal, detail

    def on_end(self) -> dict:
        return {"inputs_intact": self.sh.intact(self.inputs)}


def build(root, job, case, timeout, ctx):
    return Harness(root, job, case, timeout, ctx)


def main(argv=None, hard_exit: bool = False) -> int:
    return rounds.wrapper_main(build, argv, __doc__, hard_exit=hard_exit)


if __name__ == "__main__":
    sys.exit(main(hard_exit=True))
