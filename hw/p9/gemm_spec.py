"""The GEMM timer's spec file and records (hw/p9/README.md sections 3 and 4). Stdlib only.

    write_spec(case, job, path)   one job.json case -> the plain-text spec of `gemm_time_<config>`
    read_spec(path)               the spec back as a dict (tests, debugging)
    read_records(path)            a records JSONL -> list of dicts
    check_records(records)        problems: records that miss a README section 3 field
    round_order(n, order_seed, case, r)   the C++ hosts' seeded round order (hw/p9/p9_rounds.cuh)

A case key that the case omits falls back to job["defaults"] (rounds, warmup_s, time_budget_s, L);
order_seed comes from the case or the job. Paths stay as the job gives them (relative to the bundle
root, where run_job.py runs the timer), unless `root` is given: relative cubin paths are then
joined to it.
"""
from __future__ import annotations

import json
import pathlib

GEMM_CONFIGS = ("coop_c1", "coop_c2", "pingpong_c1", "sm100_1sm_c1", "sm100_2sm_c2")
ARCH = {"coop_c1": "sm_90a", "coop_c2": "sm_90a", "pingpong_c1": "sm_90a",
        "sm100_1sm_c1": "sm_100a", "sm100_2sm_c2": "sm_100a"}
DEFAULTED = ("rounds", "warmup_s", "time_budget_s", "L")
EXPECT = ("exact", "any")

# README section 3: the fields each record kind carries
FIELDS = {
    "batch": ("rec", "job", "case", "harness", "kernel", "arch", "shape", "data_seed", "variant", "round", "pos",
              "primer", "L", "ms", "enqueue_ms", "gpu_uuid", "t_s"),
    "check": ("rec", "job", "case", "variant", "phase", "expect", "ok", "detail", "gpu_uuid"),
    "warmup": ("rec", "job", "case", "seconds", "batches", "gpu_uuid"),
    "case": ("rec", "job", "case", "harness", "kernel", "arch", "shape", "data_seed", "L", "rounds_done",
             "stopped_by", "elapsed_s", "launch", "variants", "ok", "error", "gpu_uuid"),
    "window": ("rec", "job", "case", "start_utc", "end_utc"),     # written by run_job.py (README §3)
}
LAUNCH_FIELDS = ("grid", "block", "cluster", "smem")


def _token(what: str, value) -> str:
    s = str(value)
    if not s or any(c.isspace() for c in s):
        raise ValueError(f"{what} {s!r}: empty or contains whitespace")
    return s


def _num(what: str, x) -> str:
    """A number as the spec writes it: ints as ints, floats by repr (both read back exactly by strtod)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{what} {x!r} is not a number")
    return str(x) if isinstance(x, int) else repr(float(x))


def _get(case: dict, job: dict, key: str):
    if key in case:
        return case[key]
    defaults = job.get("defaults") or {}
    if key in defaults:
        return defaults[key]
    raise ValueError(f"case {case.get('case')!r}: no {key!r} in the case or the job defaults")


def spec_lines(case: dict, job: dict, root: str | pathlib.Path | None = None) -> list[str]:
    """The spec of one gemm case, as lines (README section 4)."""
    if case.get("harness", "gemm") != "gemm":
        raise ValueError(f"case {case.get('case')!r}: harness {case.get('harness')!r} is not gemm")
    kernel = case.get("kernel")
    if kernel is not None and kernel not in GEMM_CONFIGS:
        raise ValueError(f"kernel {kernel!r} is not one of {GEMM_CONFIGS}")
    if kernel is not None and case.get("arch") is not None and case["arch"] != ARCH[kernel]:
        raise ValueError(f"kernel {kernel} is {ARCH[kernel]}, not {case['arch']}")
    shape = case.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or not all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape):
        raise ValueError(f"gemm shape must be [M, N, K] of positive ints, not {shape!r}")
    entry = (case.get("harness_args") or {}).get("entry")
    if not entry:
        raise ValueError("harness_args.entry is missing")
    order_seed = case.get("order_seed", job.get("order_seed"))
    if order_seed is None:
        raise ValueError("no order_seed in the case or the job")
    L = int(_get(case, job, "L"))
    rounds = int(_get(case, job, "rounds"))
    if L < 1 or rounds < 1:
        raise ValueError(f"L {L} and rounds {rounds} must be >= 1")
    baseline = _token("baseline", case.get("baseline", "shipped"))
    lines = [
        f"job {_token('job', job['job'])}",
        f"case {_token('case', case['case'])}",
        f"m {shape[0]}", f"n {shape[1]}", f"k {shape[2]}",
        f"data_seed {int(case['data_seed'])}",
        f"L {L}",
        f"rounds {rounds}",
        f"warmup_s {_num('warmup_s', _get(case, job, 'warmup_s'))}",
        f"time_budget_s {_num('time_budget_s', _get(case, job, 'time_budget_s'))}",
        f"order_seed {int(order_seed)}",
        f"baseline {baseline}",
        f"entry {_token('entry', entry)}",
    ]
    names = []
    for v in case.get("variants") or []:
        name = _token("variant", v["name"])
        if name in names:
            raise ValueError(f"variant {name} twice")
        names.append(name)
        expect = v.get("expect", "exact")
        if expect not in EXPECT:
            raise ValueError(f"variant {name}: expect {expect!r} not in {EXPECT}")
        if v.get("builtin"):
            if name != "native":
                raise ValueError(f"variant {name}: only 'native' may be built in")
            path = "-"
        else:
            path = v.get("cubin")
            if not path:
                raise ValueError(f"variant {name}: no cubin")
            if root is not None and not pathlib.PurePath(path).is_absolute():
                path = str(pathlib.Path(root) / path)
            path = _token(f"variant {name} cubin", path)
        lines.append(f"variant {name} {expect} {path}")
    if not names:
        raise ValueError("no variants")
    if baseline not in names:
        raise ValueError(f"baseline {baseline} is not a variant")
    return lines


def write_spec(case: dict, job: dict, path, root: str | pathlib.Path | None = None) -> pathlib.Path:
    """Write the README section 4 spec of `case` (a job.json case) to `path`."""
    path = pathlib.Path(path)
    path.write_text("\n".join(spec_lines(case, job, root)) + "\n")
    return path


def read_spec(path) -> dict:
    """{key: value string, ..., "variants": [{"name", "expect", "path"}]} (the C++ reader's rules)."""
    out: dict = {"variants": []}
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        rest = rest.strip()
        if key == "variant":
            name, expect, p = rest.split()
            out["variants"].append({"name": name, "expect": expect, "path": p})
        else:
            if key in out:
                raise ValueError(f"key {key} twice")
            out[key] = rest
    return out


def read_records(path) -> list[dict]:
    """Every record of a records JSONL file (blank lines skipped)."""
    out = []
    with open(path) as fh:
        for no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{no}: {e}") from None
    return out


def check_records(records: list[dict]) -> list[str]:
    """Problems with records against README section 3: unknown `rec`, missing fields, a launch
    without grid/block/cluster/smem, a batch whose ms is not a positive number."""
    problems = []
    for i, r in enumerate(records):
        kind = r.get("rec")
        if kind not in FIELDS:
            problems.append(f"record {i}: unknown rec {kind!r}")
            continue
        missing = [f for f in FIELDS[kind] if f not in r]
        if missing:
            problems.append(f"record {i} ({kind}): missing {missing}")
        if kind == "batch" and not (isinstance(r.get("ms"), (int, float)) and r["ms"] > 0):
            problems.append(f"record {i}: ms {r.get('ms')!r}")
        if kind == "case" and r.get("launch") is not None:
            lm = [f for f in LAUNCH_FIELDS if f not in r["launch"]]
            if lm:
                problems.append(f"record {i} (case): launch misses {lm}")
    return problems


# ---------------------------------------------------------------------------------- round order

M64 = (1 << 64) - 1


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def _fnv1a64(s: str) -> int:
    h = 1469598103934665603
    for c in s.encode():
        h = ((h ^ c) * 1099511628211) & M64
    return h


def round_order(n: int, order_seed: int, case: str, r: int) -> list[int]:
    """The order of n variants in round r, as p9::round_order computes it (Fisher-Yates driven by
    splitmix64 seeded with order_seed, FNV-1a of the case name and r; rejection sampling)."""
    state, z = _splitmix64(order_seed & M64)
    state = z ^ _fnv1a64(case)
    state, z = _splitmix64(state)
    state = z ^ (r & M64)
    v = list(range(n))
    for i in range(n, 1, -1):
        limit = M64 - M64 % i
        while True:
            state, x = _splitmix64(state)
            if x < limit:
                break
        j = x % i
        v[i - 1], v[j] = v[j], v[i - 1]
    return v
