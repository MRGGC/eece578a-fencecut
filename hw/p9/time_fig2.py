#!/usr/bin/env python3
"""P9 timing of one Figure-2 case (hw/p9/README.md section 1) with runner/fig2.py's inputs and check.

    python3 -m hw.p9.time_fig2 --job job.json --case CASE --records out/case.jsonl

Run from the bundle root (run_job.py does, in a child process of its own). Stdlib only plus libcuda.

Job fields of a fig2 case (README section 2):
  shape         [n_iterations, k_rare], e.g. [64, 4]
  harness_args  {"lib": "lib/fig2"          directory with fig2.py (a copy of runner/fig2.py) and
                                            trdrv.py (a copy of hw/triton/trdrv.py: streams, events),
                 "rare_iterations": [...]   the rare iterations (fig2.rare_pattern(n, k), written by
                                            hw/p9/bundle.py; the worker checks them against k; if
                                            absent the worker computes rare_pattern(n, k) itself),
                 "entry": "fig2",           the kernel's name (default "fig2"),
                 "launch_ref": {...}}       where it came from (recorded only)

The kernel is fig2(q, k, out, rare, iterations): 64 CTAs of 128 threads, static shared memory only
(fig2.CTAS, fig2.THREADS), as fig2.run_shape launches it. Inputs: fig2.inputs(n), uploaded once with
the rare flags; the expectation fig2.expected(q, k, flags) is computed once. runner/cuda.py launches
synchronously, so this wrapper drives the same cubins through trdrv (stream, events).

check(v): the output prefilled with fig2.SENTINEL (0xA5), one launch, compared word for word with
the expectation (detail: wrong_words, d_hash). `data_seed` does not change the inputs (they are
deterministic); it is recorded.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from array import array

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hw.p9 import rounds  # noqa: E402


def flags_for(fig2, n: int, k: int, rare: list | None) -> list[int]:
    if rare is None:
        return fig2.rare_pattern(n, k)
    return fig2.flags_of({"iterations": n, "rare": k, "rare_iterations": list(rare)})


class Harness:
    def __init__(self, root: str, job: dict, case: dict, timeout: float, ctx: dict):
        ha = case.get("harness_args") or {}
        lib = os.path.join(root, ha.get("lib", "lib/fig2"))
        self.fig2 = fig2 = rounds.load_module("p9_fig2", os.path.join(lib, "fig2.py"))
        self.drv = drv = rounds.load_module("p9_fig2_trdrv", os.path.join(lib, "trdrv.py"))
        self.timeout = timeout
        n, kr = (int(x) for x in case["shape"])
        flags = flags_for(fig2, n, kr, ha.get("rare_iterations"))
        ex = ctx["extra"]
        ex["rare_iterations"] = [i for i, f in enumerate(flags) if f]
        for v in case["variants"]:
            if v.get("builtin"):
                raise ValueError(f"variant {v['name']}: builtin variants exist only for gemm cases")
        dev = drv.Device(0)
        self.dev = dev
        info = dev.info()
        ctx["gpu_uuid"] = info["uuid"]
        ex["device"] = {k: info.get(k) for k in ("name", "cc", "sm_count", "clock_khz", "cuda_driver_version")}
        if not rounds.arch_ok(case.get("arch", ""), info["cc"]):
            raise RuntimeError(f"wrong GPU: {info['name']} cc {info['cc']} for {case.get('arch')}")
        if not fig2.check_sentinel():
            raise RuntimeError("the sentinel word is an expected word")
        ctx["launch"] = {"grid": [fig2.CTAS, 1, 1], "block": [fig2.THREADS, 1, 1], "cluster": [1, 1, 1], "smem": 0}
        ex["tiles"] = fig2.CTAS * n
        q, kk = fig2.inputs(n)
        want = fig2.expected(q, kk, flags)
        self.want, self.want_b = want, want.tobytes()
        self.want_sha = hashlib.sha256(self.want_b).hexdigest()
        self.inputs = {"q": q.tobytes(), "k": kk.tobytes(), "rare": array("i", flags).tobytes()}
        self.ptrs = {t: dev.alloc(len(b)) for t, b in self.inputs.items()}
        self.out_bytes = len(self.want_b)
        self.ptrs["out"] = dev.alloc(self.out_bytes)
        for t, b in self.inputs.items():
            dev.h2d(self.ptrs[t], b)
        P = self.ptrs
        self.params = drv.Params(ctypes.c_uint64(P["q"]), ctypes.c_uint64(P["k"]), ctypes.c_uint64(P["out"]),
                                 ctypes.c_uint64(P["rare"]), ctypes.c_int(n))
        self.stream = dev.stream()
        entry = ha.get("entry", "fig2")
        self.funcs, self.mods, info_f = {}, {}, {}
        for v in case["variants"]:   # one module per variant, aa included
            with open(os.path.join(root, v["cubin"]), "rb") as f:
                mod = dev.load_module(f.read())
            fn = dev.function(mod, entry)
            self.mods[v["name"]], self.funcs[v["name"]] = mod, fn
            info_f[v["name"]] = {"registers": dev.func_attr(fn, drv.FUNC_ATTR_NUM_REGS),
                                 "static_smem": dev.func_attr(fn, drv.FUNC_ATTR_SHARED_SIZE_BYTES),
                                 "local_bytes": dev.func_attr(fn, drv.FUNC_ATTR_LOCAL_SIZE_BYTES),
                                 "occupancy": dev.occupancy(fn, fig2.THREADS, 0)}
        ex["func_info"] = info_f
        ex["expected_sha256"] = self.want_sha
        self.eb = rounds.EventBatch(drv, dev, self.stream)
        self.args = {v: self.eb.prepare(fn, (fig2.CTAS, 1, 1), fig2.THREADS, 0, self.params.array)
                     for v, fn in self.funcs.items()}

    def launch_batch(self, v: str, L: int):
        return self.eb.run(self.args[v], L, v)

    def check(self, v: str):
        dev, fig2 = self.dev, self.fig2
        dev.memset8(self.ptrs["out"], fig2.SENTINEL, self.out_bytes, self.stream)
        dev.launch(self.funcs[v], (fig2.CTAS, 1, 1), fig2.THREADS, self.params.array, 0, self.stream)
        dev.wait(self.stream, self.timeout, f"fig2.{v}")
        got = dev.d2h(self.ptrs["out"], self.out_bytes, self.stream)
        if got == self.want_b:
            return True, {"d_hash": self.want_sha, "wrong_words": 0, "mismatches": 0}
        wrong = fig2.wrong_words(array("i", got), self.want)
        return False, {"d_hash": hashlib.sha256(got).hexdigest(), "wrong_words": wrong, "mismatches": wrong}

    def on_end(self) -> dict:
        intact = all(self.dev.d2h(self.ptrs[t], len(b)) == b for t, b in self.inputs.items())
        return {"inputs_intact": intact}


def build(root, job, case, timeout, ctx):
    return Harness(root, job, case, timeout, ctx)


def main(argv=None, hard_exit: bool = False) -> int:
    return rounds.wrapper_main(build, argv, __doc__, hard_exit=hard_exit)


if __name__ == "__main__":
    sys.exit(main(hard_exit=True))
