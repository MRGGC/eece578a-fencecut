#!/usr/bin/env python3
"""P6a: score the litmus re-placement runs (results/p6a-prereg.md) and write results/p6a-litmus-hw.{json,md}.

Input: the `out/` directories the P6a jobs return (out/main/results.jsonl.gz, out/gate/...), or tma-litmus
`*.results.jsonl[.gz]` files. Records are scored the way tma-litmus scripts/analyze.py scores them (validated on
its historical confirm results, tests/test_p6a_analyze.py):

- the trial unit is a launch; round 0 (`warmup`) is dropped; invalid launches are counted apart;
- a weak launch has a vector with a word of the layout's weak classes, over every vector (`weak_of`);
- weak at-risk vectors are the weak words of the layout's at-risk bucket / 4, rounded up (`bucket_weak`);
- weak rows (one CTA and iteration of the at-risk bucket) are exact for a one-vector bucket or a launch without
  a weak vector, else estimated from the runner's row scan (`row_count`);
- Clopper-Pearson 95 % bounds (the same incomplete-beta code).

A group is (GPU model, GPU UUID, family, context, settings hash, phase, arm label). The arm's kind comes from the
bundle's aliased registry (`fencecut` field of the alias rows) and the label (`pT`, `pF`, `ctl_*`, ...).
Verdicts (results/p6a-prereg.md) are per (GPU model, family, context, arm) for the fencecut arms, after the
cell validity checks of that (GPU model, family, context).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parent.parent
TL = ROOT.parent.parent.parent / "CPSC_521" / "project" / "tma-litmus"
DEFAULT_REGISTRIES = [ROOT / "build" / "jobs" / "p6a_h100" / "build" / "registry.json",
                      ROOT / "build" / "jobs" / "p6a_b200" / "build" / "registry.json"]
OUT_JSON = ROOT / "results" / "litmus-hw.json"
OUT_MD = ROOT / "results" / "litmus-hw.md"

WORDS_PER_VEC = 4
ALPHA = 0.05
DEFAULT_WEAK = ("older", "newer")
# (at-risk bucket, weak classes, separately reported classes) per layout: tma-litmus runner/layouts/<name>.py
# AT_RISK_BUCKET / WEAK_CLASSES / SEPARATE_CLASSES (checked against those files by the tests).
LAYOUT_SCORING = {
    "mpa": (0, ("older",), ()), "mpx": (0, ("older",), ()), "wga": (0, ("older",), ()), "tca": (0, ("older",), ()),
    "cowr": (1, ("older",), ()), "corw": (0, ("newer",), ("older",)), "war": (0, ("newer",), ("older",)),
}
PER_LAUNCH_KNOBS = ("delay", "jitter", "x_vec")
NOT_IN_SETTINGS_HASH = {"family", "rows", "rounds", "time_budget_s", "seed", "phase", "max_anomaly_records",
                        "per_cta", "weak", *PER_LAUNCH_KNOBS}
NO_CONTEXT = "—"
# Controls. tma-litmus CONTROL_CLASSES: every word of the at-risk bucket in these classes (and some word).
CONTROL_CLASSES = {"ctl_no_copy": ("unwritten",), "ctl_copy_done_first": ("older", "shared_sentinel"),
                   "ctl_wrong_stage": ("older", "newer", "shared_sentinel"), "ctl_load_first": ("newer",),
                   "ctl_consume_first": ("match",)}
# Positive controls without a class rule: weak in >= WEAK_FRACTION of the launches (tma-litmus P3/P7 reports).
POSITIVE_CONTROLS = ("nosync", "self", "bar_handoff")
PAIR_TWIN = "__plc_pair"
# Deviation D1: a __plc_pair twin whose kept fences close the test pair under the relaxed reading (decided from the
# build by scripts/p6a_pair_twins.py) is no placebo under the headline model: an outcome, not a validity check.
PAIR_TWINS_JSON = pathlib.Path(__file__).resolve().parents[1] / "results/litmus-hw-pair-twins.json"
ARCH_OF_MODEL = (("H100", "sm_90a"), ("B200", "sm_100a"))


def d1_twins(path: pathlib.Path = PAIR_TWINS_JSON) -> set[tuple[str, str, str]]:
    """(arch, family, twin row) of the pair twins closed under relaxed; empty when the record is missing."""
    if not path.exists():
        return set()
    return {(x["arch"], x["family"], x["twin_row"]) for x in json.loads(path.read_text())
            if not x["placebo_under_relaxed"]}


def arch_of(model: str) -> str | None:
    return next((a for m, a in ARCH_OF_MODEL if m in model), None)
GATE_SUFFIX = "@gate"        # the job gate entry (prereg "Job gate"): reported, kept out of the verdicts

# The prereg's numbers (results/p6a-prereg.md).
WEAK_FRACTION = 0.9          # none, every twin, pF, positive controls: >= 18 of 20
MIN_PER_UUID = 12            # launches per UUID for the >= 90 % rule (frozen rule 2); fewer: pooled
MIN_POOLED = 20              # the pool of UUIDs below MIN_PER_UUID needs this many launches
FAIL_MIN_LAUNCHES = 3        # Fails: >= 3 weak launches on each of >= 2 UUIDs
FAIL_MIN_UUIDS = 2
FENCECUT_KINDS = ("new", "inherited", "pT")
LOAD_SHAPES = ("corw", "war")


# ---------------------------------------------------------------------------------- statistics (tma-litmus)
def betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1_000_000):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * betacf(a, b, x) / a
    return 1 - math.exp(log_front) * betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-9 * hi:
            break
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else beta_ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


# ---------------------------------------------------------------------------------- scoring (tma-litmus)
@dataclass(frozen=True)
class Scoring:
    weak: tuple[str, ...]
    at_risk: int | None
    separate: tuple[str, ...]


def scoring(layout: str) -> Scoring:
    bucket, weak, sep = LAYOUT_SCORING.get(layout, (None, DEFAULT_WEAK, ()))
    return Scoring(weak, bucket, sep)


def weak_of(record: dict, weak: tuple[str, ...]) -> int:
    if "vec_classes" in record:
        return sum(record["vec_classes"].get(c, 0) for c in weak)
    words = sum(n for bucket in record["counts"].values() for c, n in bucket.items() if c in weak)
    return math.ceil(words / WORDS_PER_VEC)


def bucket_weak(counts: dict, bucket: int, weak: tuple[str, ...]) -> int:
    words = sum(n for c, n in counts.get(str(bucket), {}).items() if c in weak)
    return math.ceil(words / WORDS_PER_VEC)


def bucket_vecs(bounds: list[int], vecs: int) -> list[int]:
    b0, b1 = bounds
    return [b0, b1 - b0, vecs - b1]


@dataclass(frozen=True)
class RowCount:
    weak: float
    trials: int
    sample: tuple[int, int] | None
    estimated: bool = False


def scan_matches(scan: dict | None, sc: Scoring) -> bool:
    return bool(scan and scan.get("ctas") and scan.get("bucket") == sc.at_risk
                and set(scan.get("classes", ())) == set(sc.weak or DEFAULT_WEAK))


def row_count(scan: dict | None, weak_vecs: int, size: int, ctas: int, iters: int, sc: Scoring) -> RowCount | None:
    trials, total = ctas * iters, ctas
    if size == 1:
        weak = min(weak_vecs, trials)
        return RowCount(weak, trials, (weak, trials))
    sample = (scan["weak_rows"], scan["rows"]) if scan_matches(scan, sc) else None
    if weak_vecs == 0:
        return RowCount(0, trials, sample)
    if sample is None:
        return None
    if scan["ctas"] >= total:
        return RowCount(scan["weak_rows"], trials, sample)
    estimate = scan["weak_rows"] * total / scan["ctas"]
    return RowCount(min(max(estimate, math.ceil(weak_vecs / size)), weak_vecs), trials, sample, True)


def settings_hash(settings: dict) -> str:
    core = {k: v for k, v in settings.items() if k not in NOT_IN_SETTINGS_HASH}
    return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:8]


def context_name(settings: dict) -> str:
    return (settings.get("extra") or {}).get("context") or settings.get("context") or NO_CONTEXT


def control_ok(r: dict, sc: Scoring) -> bool | None:
    allowed = CONTROL_CLASSES.get(r["row"])
    if allowed is None:
        return None
    counts = r.get("counts", {})
    buckets = [counts.get(str(sc.at_risk), {})] if sc.at_risk is not None else list(counts.values())
    seen = {c for b in buckets for c, n in b.items() if n}
    return bool(seen) and seen <= set(allowed)


def quantiles(xs: list[float]) -> dict | None:
    if not xs:
        return None
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, max(0, round(p * (len(s) - 1))))]   # noqa: E731
    return {"n": len(s), "p10": q(0.1), "median": statistics.median(s), "p90": q(0.9), "max": s[-1]}


def pooled_summary(summaries: list[dict]) -> dict | None:
    """Several launches' latency or stamp summaries: lowest p01, median of the medians, highest p99."""
    if not summaries:
        return None
    return {"p01": min(l.get("p01", l.get("min", 0)) for l in summaries),
            "median": statistics.median(l["median"] for l in summaries),
            "p99": max(l.get("p99", l.get("max", 0)) for l in summaries), "launches": len(summaries)}


# ---------------------------------------------------------------------------------- loading
@dataclass(frozen=True)
class Key:
    model: str
    uuid: str
    family: str
    context: str
    settings: str
    phase: str
    arm: str


@dataclass
class Group:
    key: Key
    row: str = ""
    row_class: str = ""
    knobs: dict = field(default_factory=dict)
    launches: int = 0             # valid, non-warmup
    weak_launches: int = 0
    weak_vecs: int = 0
    invalid: int = 0
    timeouts: int = 0
    risk_weak: int = 0
    risk_trials: int = 0
    risk_launches: int = 0        # launches with a weak at-risk vector
    row_weak: float = 0.0
    row_trials: int = 0
    row_launches: int = 0
    row_estimated: bool = False
    sample_weak: int = 0
    sample_trials: int = 0
    separate: Counter = field(default_factory=Counter)
    layout_classes: Counter = field(default_factory=Counter)    # at-risk bucket word classes
    control_ok: int = 0
    control_checked: int = 0
    kernel_ms: list = field(default_factory=list)
    latencies: list = field(default_factory=list)
    stamps: dict = field(default_factory=lambda: defaultdict(list))
    jobs: set = field(default_factory=set)
    cubins: set = field(default_factory=set)
    regs: int | None = None
    occupancy: int | None = None
    weight: int = 1

    def to_json(self) -> dict:
        lo, hi = clopper_pearson(self.weak_launches, self.launches)
        rw, rt = (self.sample_weak, self.sample_trials) if self.row_estimated else (round(self.row_weak), self.row_trials)
        has_rows = self.launches > 0 and self.row_launches == self.launches
        rlo, rhi = clopper_pearson(rw, rt) if has_rows else (None, None)
        return {"model": self.key.model, "uuid": self.key.uuid, "family": self.key.family, "context": self.key.context,
                "settings": self.key.settings, "phase": self.key.phase, "arm": self.key.arm, "row": self.row,
                "row_class": self.row_class, "knobs": self.knobs, "weight": self.weight,
                "launches": self.launches, "invalid": self.invalid, "timeouts": self.timeouts,
                "weak_launches": self.weak_launches, "launch_rate_cp95": [lo, hi], "weak_vecs": self.weak_vecs,
                "risk_weak_vecs": self.risk_weak, "risk_trials": self.risk_trials, "risk_launches": self.risk_launches,
                "weak_rows": self.row_weak if has_rows else None, "row_trials": self.row_trials if has_rows else None,
                "rows_estimated": self.row_estimated, "row_sample": [self.sample_weak, self.sample_trials],
                "row_rate_cp95": [rlo, rhi], "separate": dict(self.separate),
                "at_risk_classes": dict(self.layout_classes),
                "control_ok": [self.control_ok, self.control_checked] if self.control_checked else None,
                "kernel_ms": quantiles(self.kernel_ms), "latency_cycles": pooled_summary(self.latencies),
                "stamp_cycles": {k: pooled_summary(v) for k, v in sorted(self.stamps.items())},
                "regs": self.regs, "occupancy": self.occupancy, "jobs": sorted(self.jobs), "cubins": sorted(self.cubins)}


def read_records(path: pathlib.Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def result_files(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(x for x in p.rglob("*") if x.name.endswith((".results.jsonl", ".results.jsonl.gz"))
                          or x.name in ("results.jsonl", "results.jsonl.gz"))
        else:
            out.append(p)
    return out


def job_name(path: pathlib.Path) -> str:
    if path.name.startswith("results.jsonl"):
        return "/".join(path.parts[-3:-1])        # <job dir>/<main|gate>
    return path.name.split(".results.jsonl")[0]


class Results:
    def __init__(self, keep_warmup: bool = False):
        self.keep_warmup = keep_warmup
        self.groups: dict[Key, Group] = {}
        self.entries: list[dict] = []
        self.errors: list[dict] = []
        self.truncated: list[dict] = []
        self.jobs: list[dict] = []

    def load(self, path: pathlib.Path) -> None:
        records = read_records(path)
        job = job_name(path)
        devices = {r["entry"]: r.get("device", {}) for r in records if r.get("kind") == "entry"}
        groups = {r["entry"]: r for r in records if r.get("kind") == "group"}
        for r in records:
            kind = r.get("kind")
            if kind == "job":
                self.jobs.append({"job": job, "utc": r.get("utc"), "runner_sha256": r.get("runner_sha256"),
                                  "registry_sha256": r.get("registry_sha256")})
            elif kind == "error":
                self.errors.append({"job": job, "entry": r.get("entry"), "error": str(r.get("error"))[:300]})
            elif kind == "truncated":
                self.truncated.append({"job": job, "entry": r.get("entry")})
            elif kind == "launch" and r.get("entry") in groups:
                dev = devices.get(r["entry"], {})
                self.add_launch(r, groups[r["entry"]], dev.get("name", "?"), r.get("gpu_uuid") or dev.get("uuid", "?"), job)
        for e, g in groups.items():
            dev = devices.get(e, {})
            self.entries.append({"job": job, "entry": e, "family": g["family"], "context": context_name(g["settings"]),
                                 "phase": g.get("phase"), "model": dev.get("name", "?"), "uuid": dev.get("uuid", "?"),
                                 "rounds": g["settings"].get("rounds"), "seed": g["settings"].get("seed")})

    def add_launch(self, r: dict, group: dict, model: str, uuid: str, job: str) -> None:
        if r.get("warmup") and not self.keep_warmup:
            return
        settings = group["settings"]
        key = Key(model, uuid, group["family"], context_name(settings), settings_hash(settings),
                  r.get("phase", group.get("phase", "?")), r.get("arm", r["row"]))
        g = self.groups.get(key)
        if g is None:
            g = self.groups[key] = Group(key, row=r["row"], row_class=r.get("row_class", ""),
                                         knobs=r.get("knobs") or {},
                                         regs=(group.get("regs") or {}).get(r["row"]),
                                         occupancy=(group.get("occupancy") or {}).get(r["row"]),
                                         weight=next((a.get("weight", 1) for a in group.get("arms", [])
                                                      if a.get("label", a.get("row")) == key.arm), 1))
        g.jobs.add(job)
        g.timeouts += r.get("timeouts", 0)
        if r.get("cubin_sha256"):
            g.cubins.add(r["cubin_sha256"][:16])
        if not r.get("valid", True):
            g.invalid += 1
            return
        sc = scoring(group.get("layout") or group["family"])
        geo = group["geometry"]
        w = weak_of(r, sc.weak)
        g.launches += 1
        g.weak_launches += w > 0
        g.weak_vecs += w
        g.separate.update({c: r.get("vec_classes", {}).get(c, 0) for c in sc.separate})
        ok = control_ok(r, sc)
        if ok is not None:
            g.control_checked += 1
            g.control_ok += ok
        buckets = group.get("role_buckets")
        if sc.at_risk is not None:
            g.layout_classes.update(r.get("counts", {}).get(str(sc.at_risk), {}))
        if sc.at_risk is not None and buckets:
            size = bucket_vecs(buckets["bounds"], geo["vecs"])[sc.at_risk]
            weak = bucket_weak(r["counts"], sc.at_risk, sc.weak)
            g.risk_weak += min(weak, geo["ctas"] * geo["iters"] * size)
            g.risk_trials += geo["ctas"] * geo["iters"] * size
            g.risk_launches += weak > 0
            rows = row_count(r.get("row_scan"), weak, size, geo["ctas"], geo["iters"], sc)
            if rows:
                g.row_weak += rows.weak
                g.row_trials += rows.trials
                g.row_launches += 1
                g.row_estimated |= rows.estimated
                if rows.sample is not None:
                    g.sample_weak += rows.sample[0]
                    g.sample_trials += rows.sample[1]
        if "kernel_ms" in r:
            g.kernel_ms.append(r["kernel_ms"])
        if "latency_cycles" in r:
            g.latencies.append(r["latency_cycles"])
        for step, s in (r.get("stamp_cycles") or {}).items():
            g.stamps[step].append(s)


# ---------------------------------------------------------------------------------- arm kinds
def load_registry_rows(paths: list[pathlib.Path]) -> dict[tuple[str, str], dict]:
    """(family, row id) -> the alias row's `fencecut` note, from the bundles' aliased registries."""
    out = {}
    for p in paths:
        if not p.exists():
            continue
        for fam in json.loads(p.read_text())["families"]:
            for row in fam["rows"]:
                if "fencecut" in row:
                    out[(fam["name"], row["id"])] = row["fencecut"]
    return out


def arm_kind(family: str, label: str, row: str, row_class: str, fc: dict) -> str:
    if label == "none":
        return "none"
    if label in ("pT", "pF"):
        return label
    if label.startswith("ctl_") or label in POSITIVE_CONTROLS or row_class == "control":
        return "control"
    note = fc.get((family, row))
    if note:
        if note.get("kind") in ("twin_all", "twin_pair"):
            return "twin"
        return note.get("kind") or "new"          # 'new' or 'inherited' (fencecut kind of the source output)
    if "__fc_" in row:
        return "twin" if "__plc_" in row else "new"
    if "@" in label:
        return "spin"
    return "placebo" if row_class == "placebo" else "hand"


# ---------------------------------------------------------------------------------- verdicts
def weak_enough(groups: list[Group]) -> dict:
    """>= 90 % weak launches on every UUID with >= MIN_PER_UUID launches; UUIDs with fewer are pooled (and the pool
    needs >= MIN_POOLED launches)."""
    per = {g.key.uuid: (g.weak_launches, g.launches) for g in groups}
    big = {u: v for u, v in per.items() if v[1] >= MIN_PER_UUID}
    small = [v for u, v in per.items() if v[1] < MIN_PER_UUID]
    checks = [(u, k, n, k >= WEAK_FRACTION * n) for u, (k, n) in big.items()]
    if small:
        k, n = sum(x[0] for x in small), sum(x[1] for x in small)
        checks.append(("pooled", k, n, n >= MIN_POOLED and k >= WEAK_FRACTION * n))
    ok = bool(checks) and all(c[3] for c in checks)
    return {"ok": ok, "per_uuid": {c[0]: f"{c[1]}/{c[2]}" + (f" (pool n < {MIN_POOLED})" if c[0] == "pooled"
                                                               and c[2] < MIN_POOLED else "") for c in checks}}


def verdict(groups: list[Group]) -> tuple[str, dict]:
    """Clean: 0 weak launches. Fails: >= 3 weak launches on each of >= 2 UUIDs. TRIAGE: anything else weak, or
    an invalid launch."""
    weak = {g.key.uuid: g.weak_launches for g in groups}
    total = sum(weak.values())
    invalid = sum(g.invalid for g in groups)
    detail = {"weak_launches": total, "launches": sum(g.launches for g in groups), "invalid": invalid,
              "per_uuid": {u: f"{g.weak_launches}/{g.launches}" for u, g in ((g.key.uuid, g) for g in groups)}}
    if sum(1 for v in weak.values() if v >= FAIL_MIN_LAUNCHES) >= FAIL_MIN_UUIDS:
        return "Fails", detail
    if total or invalid:
        return "TRIAGE", detail
    return "Clean", detail


def analyze(res: Results, fc: dict, d1: set | None = None) -> dict:
    d1 = d1_twins() if d1 is None else d1
    cells = defaultdict(list)
    for g in res.groups.values():
        cells[(g.key.model, g.key.family, g.key.context, g.key.phase)].append(g)
    out = []
    for (model, family, context, phase), gs in sorted(cells.items()):
        by_arm = defaultdict(list)
        for g in gs:
            by_arm[g.key.arm].append(g)
        kinds = {arm: arm_kind(family, arm, v[0].row, v[0].row_class, fc) for arm, v in by_arm.items()}
        problems = []
        # controls
        controls = {}
        for arm, v in by_arm.items():
            if kinds[arm] != "control":
                continue
            if any(g.control_checked for g in v):
                ok = sum(g.control_ok for g in v) == sum(g.control_checked for g in v) and sum(g.invalid for g in v) == 0
                controls[arm] = {"ok": ok, "rule": f"at-risk words in {CONTROL_CLASSES[v[0].row]}",
                                 "launches": f"{sum(g.control_ok for g in v)}/{sum(g.control_checked for g in v)}"}
            else:
                # prereg rule 1: weak in >= 90 % of their launches (pooled; rule 2's launch minimum is not part of it)
                k, n = sum(g.weak_launches for g in v), sum(g.launches for g in v)
                controls[arm] = {"ok": n > 0 and k >= WEAK_FRACTION * n, "rule": "positive control: >= 90 % weak",
                                 "pooled": f"{k}/{n}", "per_uuid": {g.key.uuid: f"{g.weak_launches}/{g.launches}" for g in v}}
            if not controls[arm]["ok"]:
                problems.append(f"control {arm} misbehaved")
        # none, twins and pF weak
        weak_needed = {arm: weak_enough(v) for arm, v in by_arm.items() if kinds[arm] in ("none", "twin", "pF")}
        deviations = []
        for arm, w in weak_needed.items():
            if not w["ok"]:
                msg = f"{arm} fails rule 2 ({w['per_uuid']})"
                # Deviation D1 (results/p6a-prereg.md): a __plc_pair twin is an outcome, not a validity check
                is_d1 = arm.endswith(PAIR_TWIN) and (arch_of(model), family, by_arm[arm][0].row) in d1
                (deviations if is_d1 else problems).append(msg)
        # regs / occupancy against none
        none_occ = {g.occupancy for g in by_arm.get("none", [])}
        none_regs = {g.regs for g in by_arm.get("none", [])}
        resources = {}
        for arm, v in by_arm.items():
            occ, regs = {g.occupancy for g in v}, {g.regs for g in v}
            resources[arm] = {"regs": sorted(x for x in regs if x is not None),
                              "occupancy": sorted(x for x in occ if x is not None)}
            if kinds[arm] in FENCECUT_KINDS + ("twin", "pF") and none_occ and occ != none_occ:
                problems.append(f"{arm}: occupancy {sorted(occ)} != none's {sorted(none_occ)}")
        valid = not problems
        valid_frozen = valid and not deviations
        arms = []
        for arm, v in sorted(by_arm.items(), key=lambda kv: (["none", "new", "inherited", "twin", "pT", "pF", "hand",
                                                                  "placebo", "spin", "control"].index(kinds[kv[0]]), kv[0])):
            rec = {"arm": arm, "kind": kinds[arm], "row": v[0].row, "groups": [g.to_json() for g in v]}
            if kinds[arm] in FENCECUT_KINDS:
                vd, detail = verdict(v)
                if not valid:
                    vd = f"{vd} (cell not valid)"
                notes = []
                if family in LOAD_SHAPES and vd == "Clean":
                    notes.append("load shape: consistent, timing-explained (not evidence for the placement)")
                if "B200" in model:
                    notes.append("B200: provisional (calibration depth)")
                rec.update({"verdict": vd, "detail": detail, "notes": notes})
            if kinds[arm] in ("none", "twin", "pF"):
                rec["weak_check"] = weak_needed[arm]
            if kinds[arm] == "control":
                rec["control"] = controls[arm]
            arms.append(rec)
        out.append({"model": model, "family": family, "context": context, "phase": phase, "valid": valid,
                    "valid_frozen_rule": valid_frozen, "deviation_d1": deviations, "gate": context.endswith(GATE_SUFFIX),
                    "problems": problems, "uuids": sorted({g.key.uuid for g in gs}), "resources": resources,
                    "arms": arms})
    return {"cells": out, "errors": res.errors, "truncated": res.truncated, "entries": res.entries, "jobs": res.jobs}


def short(uuid: str) -> str:
    return uuid.removeprefix("GPU-")[:8]


def fmt_cp(x: list) -> str:
    return "—" if x[0] is None else f"[{x[0]:.3g}, {x[1]:.3g}]"


BUILD = pathlib.Path(__file__).resolve().parents[1] / "build/p6a"
GPU_OF_ARCH = {"sm_90a": "h100", "sm_100a": "b200"}


def coverage(build: pathlib.Path = BUILD) -> list[dict] | None:
    """Every changed fencecut litmus output (build/p6a/dedupe.json), per arch and family: run on hardware (its
    SASS group was an arm of a P6a run), inherited only (equal in SASS to a confirmed hand row, cited, not run),
    or untested."""
    try:
        ded = json.loads((build / "dedupe.json").read_text())["outputs"]
        plan = json.loads((build / "plan.json").read_text())["gpus"]
    except (OSError, KeyError, ValueError):
        return None
    ran: dict = {}
    for gpu, gp in plan.items():
        arms = {(r["family"], a["row"]) for r in gp.get("runs", []) for a in r["arms"] if a.get("weight", 0) > 0}
        for family, groups in gp.get("groups", {}).items():
            for g in groups:
                for m in g["members"]:
                    ran[(gpu, family, m)] = (family, g["row"]) in arms
    rows = defaultdict(Counter)
    for o in ded:
        if not o.get("changed"):
            continue
        gpu = GPU_OF_ARCH.get(o["arch"])
        hit = ran.get((gpu, o["family"], f"{o['row']}:{o['mode']}.{o['operation']}"))
        what = "run" if hit else ("inherited only" if o["kind"] == "inherited" else "untested")
        rows[(o["arch"], o["family"])][what] += 1
    return [{"arch": a, "family": f, **{k: c.get(k, 0) for k in ("run", "inherited only", "untested")}}
            for (a, f), c in sorted(rows.items())]


def coverage_md(cov: list[dict] | None) -> list[str]:
    if not cov:
        return []
    L = ["## Coverage of the changed outputs", "",
         "Every fencecut litmus output that differs from its input (`build/p6a/dedupe.json`, all modes and both "
         "operations): *run* = its SASS group ran as an arm; *inherited only* = equal in SASS to a CPSC 521-confirmed "
         "hand row and cited, not run; *untested* = neither (families with no race window on hardware, e.g. `mpa_ca*`, "
         "`cld`, `gla`, or sm_100a families other than mpa and tca).", "",
         "| arch | family | run | inherited only | untested |", "|---|---|---|---|---|"]
    tot = Counter()
    for r in cov:
        L.append(f"| {r['arch']} | {r['family']} | {r['run']} | {r['inherited only']} | {r['untested']} |")
        for k in ("run", "inherited only", "untested"):
            tot[(r["arch"], k)] += r[k]
    for a in sorted({r["arch"] for r in cov}):
        L.append(f"| **{a}** | all | **{tot[(a, 'run')]}** | **{tot[(a, 'inherited only')]}** | **{tot[(a, 'untested')]}** |")
    return L + [""]


def stamp_table(c: dict) -> list[str]:
    """Stamp timing per arm (cycles; median of the launches' medians, pooled over UUIDs): how far each arm's fences
    shift the race window, next to the spin rungs (delay only) and the twins (MEMBAR only). Recorded, not tested."""
    steps = sorted({s for a in c["arms"] for g in a["groups"] for s in (g.get("stamp_cycles") or {})})
    if not steps:
        return []
    L = [f"Stamp timing, cycles (median of launch medians; [p01, p99] over launches): "
         f"{', '.join(f'`{s}`' for s in steps)}. Reported, not tested.", "",
         "| arm | kind | weak launches | " + " | ".join(f"`{s}`" for s in steps) + " |",
         "|---|---|---|" + "---|" * len(steps)]
    for a in c["arms"]:
        cells = []
        for s in steps:
            xs = [g["stamp_cycles"][s] for g in a["groups"] if (g.get("stamp_cycles") or {}).get(s)]
            cells.append("—" if not xs else f"{statistics.median(x['median'] for x in xs):.0f} "
                         f"[{min(x['p01'] for x in xs):.0f}, {max(x['p99'] for x in xs):.0f}]")
        w = sum(g["weak_launches"] for g in a["groups"]), sum(g["launches"] for g in a["groups"])
        L.append(f"| `{a['arm']}` | {a['kind']} | {w[0]}/{w[1]} | " + " | ".join(cells) + " |")
    return L + [""]


def summary(rep: dict) -> list[str]:
    """Per GPU model: cells valid, fencecut verdicts by kind, and how often the must-be-weak arms were weak."""
    L = ["## Summary", "", "Inherited evidence (outputs equal in SASS to a CPSC 521-confirmed hand row): "
         "`results/litmus-hw-dedupe.md`. Deviations from the pre-registration: its \"Deviations\" section.", "",
         "| GPU | UUIDs | cells valid (frozen rule 2) | fencecut verdicts | of them in cells valid under the frozen rules | "
         "informative: new store-shape arms + pT | none / `__plc_all` twins / pF weak | `__plc_pair` twins as relaxed predicts |",
         "|---|---|---|---|---|---|---|---|"]
    by_model = defaultdict(list)
    for c in rep["cells"]:
        if not c.get("gate"):
            by_model[c["model"]].append(c)
    for model, cells in sorted(by_model.items()):
        verdicts, must, pair, frozen, informative = Counter(), [0, 0], [0, 0], Counter(), Counter()
        for c in cells:
            for a in c["arms"]:
                if "verdict" in a:
                    verdicts[f"{a['verdict']} ({a['kind']})"] += 1
                    if c["valid_frozen_rule"]:
                        frozen[a["verdict"]] += 1
                    if c["family"] not in LOAD_SHAPES and a["kind"] in ("new", "pT"):
                        informative[a["verdict"]] += 1
                if "weak_check" in a:
                    if a["arm"].endswith(PAIR_TWIN):
                        # relaxed predicts: weak unless the twin is closed under relaxed (D1 twins)
                        expect_weak = not any(a["arm"] in p for p in c.get("deviation_d1", []))
                        pair[0] += a["weak_check"]["ok"] == expect_weak
                        pair[1] += 1
                    else:
                        must[0] += a["weak_check"]["ok"]
                        must[1] += 1
        uuids = sorted({u for c in cells for u in c["uuids"]})
        L.append(f"| {model} | {len(uuids)} | {sum(c['valid'] for c in cells)}/{len(cells)} "
                 f"({sum(c['valid_frozen_rule'] for c in cells)}/{len(cells)}) | "
                 f"{', '.join(f'{n} {k}' for k, n in sorted(verdicts.items()))} | "
                 f"{', '.join(f'{n} {k}' for k, n in sorted(frozen.items()))} | "
                 f"{', '.join(f'{n} {k}' for k, n in sorted(informative.items()))} | {must[0]}/{must[1]} | {pair[0]}/{pair[1]} |")
    return L + ["", "Reading: load-shape cells (corw, war) are consistent but timing-explained; inherited arms carry the "
                "depth of the CPSC 521 result they equal; a Clean arm at 16 launches per UUID has a 95 % upper bound of "
                "0.21 per launch (0.11 pooled over two UUIDs). The `__plc_pair` column counts twins that behaved as "
                "the relaxed reading predicts from the build (`results/litmus-hw-pair-twins.json`): weak when open under "
                "relaxed, clean when closed (only `pf_i__fc_so` in mpa_relay and mpx).", ""]


def markdown(rep: dict) -> list[str]:
    L = ["# Litmus tests re-placed by fencecut, on hardware (generated by eval/p6a_analyze.py)", "",
         "Rules: results/p6a-prereg.md. Round 0 excluded. A weak launch has a vector of the layout's weak classes; "
         "weak rows are at-risk-bucket rows (`~` estimated from the row scan).", ""]
    if rep["errors"] or rep["truncated"]:
        L += [f"**Errors:** {len(rep['errors'])}; truncated entries: {len(rep['truncated'])}.", ""]
    L += summary(rep)
    L += coverage_md(rep.get("coverage"))
    L += ["## Verdicts", "", "| GPU | family | context | arm | kind | verdict | weak launches / launches per UUID | notes |",
          "|---|---|---|---|---|---|---|---|"]
    for c in rep["cells"]:
        if c.get("gate"):
            continue        # prereg "Job gate": reported in the cells, kept out of the verdicts
        for a in c["arms"]:
            if "verdict" in a:
                L.append(f"| {c['model']} | {c['family']} | {c['context']} | `{a['arm']}` | {a['kind']} | {a['verdict']} | "
                         f"{'; '.join(f'{short(u)} {v}' for u, v in a['detail']['per_uuid'].items())} | {'; '.join(a['notes'])} |")
    L += ["", "## Cells", ""]
    for c in rep["cells"]:
        L += [f"### {c['model']} {c['family']} {c['context']} ({c['phase']})", "",
              ("Job gate entry: reported, not scored. " if c.get("gate") else "") +
              f"Valid: **{c['valid']}**" + (f" ({'; '.join(c['problems'])})" if c["problems"] else "") +
              (f". Under the frozen rule 2 without deviation D1: **{c['valid_frozen_rule']}** "
               f"({'; '.join(c['deviation_d1'])})" if c.get("deviation_d1") else "") +
              f". UUIDs: {', '.join(short(u) for u in c['uuids'])}.", "",
              "| arm | kind | UUID | launches | invalid | weak launches [CP95] | weak rows / trials [CP95] | kernel ms p50 | regs | occ |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for a in c["arms"]:
            for g in a["groups"]:
                rows = "—" if g["weak_rows"] is None else (
                    f"{'~' if g['rows_estimated'] else ''}{g['weak_rows']:.0f} / {g['row_trials']} {fmt_cp(g['row_rate_cp95'])}")
                km = g["kernel_ms"]["median"] if g["kernel_ms"] else "—"
                L.append(f"| `{a['arm']}` | {a['kind']} | {short(g['uuid'])} | {g['launches']} | {g['invalid']} | "
                         f"{g['weak_launches']} {fmt_cp(g['launch_rate_cp95'])} | {rows} | {km} | {g['regs']} | {g['occupancy']} |")
        L.append("")
        L += stamp_table(c)
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=pathlib.Path, help="job out/ dirs or *.results.jsonl[.gz]")
    ap.add_argument("--registry", action="append", type=pathlib.Path, help="aliased registry (default: both bundles')")
    ap.add_argument("--keep-warmup", action="store_true")
    ap.add_argument("--no-gate", action="store_true", help="leave out the gate entries (out/gate)")
    ap.add_argument("--json", type=pathlib.Path, default=OUT_JSON)
    ap.add_argument("--md", type=pathlib.Path, default=OUT_MD)
    args = ap.parse_args(argv)
    res = Results(args.keep_warmup)
    files = [f for f in result_files(args.paths) if not (args.no_gate and "gate" in f.parts)]
    for f in files:
        res.load(f)
    rep = analyze(res, load_registry_rows(args.registry or DEFAULT_REGISTRIES))
    rep["files"] = [str(f) for f in files]
    rep["coverage"] = coverage()
    args.json.write_text(json.dumps(rep, indent=1, default=list) + "\n")
    args.md.write_text("\n".join(markdown(rep)) + "\n")
    print(f"{len(files)} files, {len(res.groups)} groups, {len(rep['cells'])} cells; wrote {args.json}, {args.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
