#!/usr/bin/env python3
"""P9 timing of one TileLang case (hw/p9/README.md section 1) with P6's launcher (hw/tilelang/run.py).

    python3 -m hw.p9.time_tilelang --job job.json --case CASE --records out/case.jsonl

Run from the bundle root (run_job.py does, in a child process of its own). Stdlib only plus libcuda.

Job fields of a tilelang case (README section 2):
  shape         [] (the shape is compiled into the kernel: run.SPECS[kernel] has it)
  harness_args  {"lib": "lib/tilelang"     directory with P6/P7's run.py and cudrv.py (copies of
                                           hw/tilelang/),
                 "kernel": "fa_fwd.sm_90a" its key in run.SPECS (launch spec: tensors, tensor maps,
                                           parameter order, grid, block, dynamic smem),
                 "launch_ref": {...}}      where it came from (recorded only)

Setup, reusing run.py unchanged: run.Kernel allocates the tensors, encodes the tensor maps, packs the
parameters once (all variants share them) and loads every variant's cubin as its own module (the
baseline under run.py's name "original"; `aa` names the same file and gets a second module); the
inputs are run.make_inputs(spec, data_seed). The baseline is launched once for the golden output
and checked against run.reference_rows (max error over tolerance <= 1).

check(v): run.Kernel.launch (output prefilled with 0xFF, one launch), output compared bitwise with
the golden (as P6): detail = d_hash, golden hash, differing elements, reference error, sentinel
count. Batches: rounds.EventBatch on the kernel's stream (cuLaunchKernel with the packed params).
"""
from __future__ import annotations

import hashlib
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hw.p9 import rounds  # noqa: E402
from hw.p9.time_triton import BASE_KEY, variant_keys  # noqa: E402


class Harness:
    def __init__(self, root: str, job: dict, case: dict, timeout: float, ctx: dict):
        ha = case["harness_args"]
        self.timeout = timeout
        run = rounds.load_module("p9_tilelang_run", os.path.join(root, ha.get("lib", "lib/tilelang"), "run.py"))
        self.run = run
        name = ha["kernel"]
        if name not in run.SPECS:
            raise KeyError(f"{name} is not in run.SPECS ({sorted(run.SPECS)})")
        spec = run.SPECS[name]
        self.spec = spec
        if case.get("shape"):
            raise ValueError(f"a tilelang shape is compiled in: job shape must be [], not {case['shape']}")
        self.keys = variant_keys(case)
        cc = rounds.ARCH_CC.get(case.get("arch", ""), None)
        entry = {"cc": cc, "variants": {self.keys[v["name"]]: {"cubin": os.path.join(root, v["cubin"])}
                                        for v in case["variants"]}}
        dev = run.cudrv.Device(0)
        info = dev.info()
        ctx["gpu_uuid"] = info["uuid"]
        ex = ctx["extra"]
        ex["device"] = {k: info.get(k) for k in ("name", "cc", "sm_count", "clock_khz", "cuda_driver_version")}
        ex["shape_name"] = run.shape_of(spec)[0]
        if not rounds.arch_ok(case.get("arch", ""), info["cc"]):
            raise RuntimeError(f"wrong GPU: {info['name']} cc {info['cc']} for {case.get('arch')}")
        ctx["launch"] = {"grid": list(spec["grid"]), "block": [spec["block"], 1, 1], "cluster": [1, 1, 1],
                         "smem": spec["smem"]}
        k = run.Kernel(dev, name, spec, entry, False)
        self.k = k
        if k.encode_error:
            raise RuntimeError(f"cuTensorMapEncodeTiled: {k.encode_error}")
        if k.load_errors:
            raise RuntimeError(f"module load: {k.load_errors}")
        ex["func_info"] = {v: k.func_info.get(key) for v, key in self.keys.items()}
        ex["ctas"] = run.ctas(spec)
        seed = int(case.get("data_seed", 0))
        self.inputs = run.make_inputs(spec, seed)
        self.rows = run.reference_rows(spec, self.inputs, seed)
        k.upload(self.inputs)
        out, _ = k.launch(BASE_KEY, timeout)
        self.golden = out
        self.golden_sha = hashlib.sha256(out).hexdigest()
        err = run.ref_error(spec, out, self.rows)
        ex["golden"] = {"sha256": self.golden_sha, "ref_max_err_over_tol": err if err != float("inf") else "inf",
                        "reference_ok": err <= 1.0, "sentinel_elements": run.sentinel_elements(out, k.out_dtype)}
        self.eb = rounds.EventBatch(run.cudrv, dev, k.stream)
        self.args = {v: self.eb.prepare(k.funcs[key], spec["grid"], spec["block"], spec["smem"], k.params.array)
                     for v, key in self.keys.items()}

    def launch_batch(self, v: str, L: int):
        return self.eb.run(self.args[v], L, v)

    def check(self, v: str):
        out, _ = self.k.launch(self.keys[v], self.timeout)
        equal = out == self.golden
        err = self.run.ref_error(self.spec, out, self.rows)
        detail = {"d_hash": self.golden_sha if equal else hashlib.sha256(out).hexdigest(),
                  "golden_hash": self.golden_sha, "reference_ok": err <= 1.0,
                  "sentinel_elements": self.run.sentinel_elements(out, self.k.out_dtype)}
        if equal:
            detail["mismatches"] = 0
        else:
            d = self.run.diff_summary(out, self.golden, self.k.out_dtype)
            detail["mismatches"] = d["differing_chunks"]   # 4 KiB chunks that differ
            detail["examples"] = d["examples"][:3]
        return equal, detail

    def on_end(self) -> dict:
        return {"inputs_intact": self.k.intact(self.inputs)}


def build(root, job, case, timeout, ctx):
    return Harness(root, job, case, timeout, ctx)


def main(argv=None, hard_exit: bool = False) -> int:
    return rounds.wrapper_main(build, argv, __doc__, hard_exit=hard_exit)


if __name__ == "__main__":
    sys.exit(main(hard_exit=True))
