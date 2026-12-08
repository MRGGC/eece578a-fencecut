#!/usr/bin/env python3
"""P9 timing analysis (hw/p9/README.md §6; personal/p9-plan.md D1, D2, D5–D8, D11, D12, Part 1).

    .venv/bin/python eval/p9_timing.py RAW_DIR... [--manifest results/p9-variants.json]
        [--config results/p9-prereg-config.json] [--out results/p9-timing] [--plots-dir results/p9-plots] [--plots]

RAW_DIR is a job directory (`results/raw/runpod/<job>/`, holding `out/`) or its `out/` itself. Writes
OUT.json (everything), OUT.md (readable tables) and the plot CSVs in --plots-dir (with --plots also the
PNGs, through eval/p9_plots.py). Every threshold comes from the config (`--prereg-config` is an alias of
`--config`); a key missing there takes the plan's default (DEFAULTS below).

Definitions (all per (job, case) = a "unit"; primer batches and round 0 dropped). The numbered rules are in
results/p9-analysis-rules.md; this list only orients:
- pair ratio t_i,r ÷ t_j,r of the batch `ms` in round r; median over rounds with the binomial
  order-statistic interval (`median_interval`, a port of CPSC 521 scripts/p6_cost.py) at ci_level;
- dev(c) = farthest point of c's ratio-to-baseline interval from 1; δ = max(delta_floor, dev(c) for the
  delta_controls present; a control that failed its output check leaves δ, loudly); native flagged if its
  interval leaves [1 − δ, 1 + δ]; too noisy if δ > delta_ceiling; "δ contains fences" when a cold control
  adds fence executions (M5);
- resolved = interval entirely outside [1 − δ, 1 + δ]; sign + when t_i > t_j;
- D5 per GPU model over distinct UUIDs (duplicate_uuid_rule); host-bound cases get no claim; claims inside
  the 2δ layout guard are 'marginal (may be layout)'; D8 exclusions; D6 separate block; D7 wording with the
  SASS class (clean prints as 'instruction stream equal');
- experiments R and F: the anchor-calibrated quantitative verdict (`calibrated_verdicts`, config r_verdict)
  is primary; the ordinal pair table (`score_models`) is descriptive;
- the dose series: ρ_dose (`_dose_rho`, `dose_verdict`) is the verdict; slope fits and comparisons describe;
- the K table, D12 geomeans (headline groups, changed kernels only), A/A by position, clocks, host time.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import functools
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]

DEFAULTS = {
    "ci_level": 0.99, "min_rounds": 100, "baseline": "shipped", "anchor": "stripped",
    "delta_floor": 0.003, "delta_controls": ["aa", "cold1", "cold2", "cold4"], "delta_ceiling": 0.02,
    "too_noisy_counts_in_d5": False, "h100_min_uuids": 2, "b200_min_uuids": 2,
    "duplicate_uuid_rule": "all-jobs-agree", "marginal_factor": 2.0, "tie_band": 1.25,
    "models": ["count", "rounds", "static"], "sensitivity_models": ["rounds_producer1"],
    "k64_shapes": {"coop_c1": ["4096x4096x64", "8192x4096x64", "8192x8192x64"],
                   "pingpong_c1": ["4096x4096x64", "8192x4096x64", "8192x8192x64"]},
    "r_verdict": {"anchor": "stripped", "reference": "shipped", "models": ["count", "rounds"],
                  "min_uuids": 2, "min_shapes": 2, "uninformative_shapes": 2, "null_effect_factor": 2.0,
                  "descriptive_shapes": {"coop_c1": ["2048x2048x2048", "1024x2048x1024"],
                                         "pingpong_c1": ["2048x2048x2048", "1024x2048x1024"]},
                  "prior_f": 0.06},
    "holds_min_concordant_frac": 0.5, "holds_discordant_scope": "all", "score_gpu_models": ["H100"],
    "dose": {"kernel": "coop_c1", "shapes": ["4096x4096x64", "8192x4096x64"],
             "arms": {"a": ["da1", "da2", "da4"], "b": ["db1", "db8", "db16", "db32"], "c": ["dc1", "dc8"]},
             "comparisons": [{"name": "count-matched, side differs d=1", "pair": ["da1", "db8"]},
                             {"name": "count-matched, side differs d=2", "pair": ["da2", "db16"]},
                             {"name": "count-matched, side differs d=4", "pair": ["da4", "db32"]},
                             {"name": "side d=1 (b vs c)", "pair": ["db1", "dc1"]},
                             {"name": "side d=8 (b vs c)", "pair": ["db8", "dc8"]},
                             {"name": "warps d=1 (a vs c)", "pair": ["da1", "dc1"]},
                             {"name": "same side, count 64 = 64", "pair": ["da1", "dc8"]},
                             {"name": "a: one more fence per warp", "pair": ["da2", "da1"]},
                             {"name": "c: seven more fences, one warp", "pair": ["dc8", "dc1"]},
                             {"name": "b: seven more fences, issuing thread", "pair": ["db8", "db1"]}],
             "predict": {"count": "b", "rounds": "a"},
             "rho": {"numerator": ["da2", "da1"], "denominator": ["dc8", "dc1"],
                     "bands": {"per warp-execution": [0.57, 2.3], "per round": [0.07, 0.29]}},
             "rho_side": {"numerator": ["db8", "db1"], "denominator": ["dc8", "dc1"]}},
    "geomean_shape": {}, "geomean_exclude_too_noisy": True, "geomean_headline": ["optimize relaxed", "repair relaxed"],
    "host_bound_frac": 0.8, "host_bound_rule": "median", "host_influenced_frac": 0.5,
    "tile_mn": {k: [128, 128] for k in ("coop_c1", "coop_c2", "pingpong_c1", "sm100_1sm_c1", "sm100_2sm_c2")},
    "f_scoring": {"kernel": "fig2.sm_90a", "shapes": ["it64_rare0", "it64_rare4", "it64_rare64"],
                  "gpu_models": ["H100"], "anchor": "none", "reference": "rr"},
    "units_per_launch": {}, "scoring_classes": ["clean", "local", "rename"],
    "claim_classes": ["clean", "local", "rename"], "geomean_classes": ["clean", "local", "rename"],
    "sensitivity_scoring_classes": ["clean"],
    "plot_c": {"kernel": "coop_c1", "shape": "4096x4096x64", "gpu": "H100"},
}

# how a SASS class is printed in claims (S1): "clean" is "instruction stream equal", never "fence-only"
CLASS_WORD = {"clean": "instruction stream equal", "local": "local", "rename": "rename", "unclean": "unclean",
              "unknown": "not in the manifest"}

# P6 variant codes (scripts/p6_variants.py CODE) plus P7's profiled por/pos: name -> (operation, mode, profiled)
P6_CODES = {"rr": ("repair", "relaxed"), "rs": ("repair", "strict"), "rd": ("repair", "defensive"),
            "rsu": ("repair", "strict-unweighted"), "ru": ("repair", "unweighted"), "ra": ("repair", "at-use"),
            "rah": ("repair", "at-use+hoist"), "or": ("optimize", "relaxed"), "os": ("optimize", "strict"),
            "od": ("optimize", "defensive"), "osu": ("optimize", "strict-unweighted"),
            "ou": ("optimize", "unweighted"), "oa": ("optimize", "at-use"), "oah": ("optimize", "at-use+hoist"),
            "por": ("optimize", "relaxed"), "pos": ("optimize", "strict")}
PROFILED = {"por", "pos"}
SMI_FMT = "%Y/%m/%d %H:%M:%S.%f"
IDLE_BIT = 0x1


# ----------------------------------------------------------------------------------------------- config

MERGED_KEYS = ("r_verdict", "f_scoring", "dose", "plot_c")


def load_config(path: pathlib.Path | None) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if path is not None and path.exists():
        raw = json.loads(path.read_text())
        for k, v in raw.items():
            if k == "schema":
                continue
            val = v["value"] if isinstance(v, dict) and "value" in v else v
            if k in MERGED_KEYS and isinstance(val, dict) and isinstance(cfg.get(k), dict):
                val = {**cfg[k], **val}           # a sub-key missing from the file keeps its default
            cfg[k] = val
    return cfg


def min_uuids(cfg: dict, model: str) -> int:
    return {"H100": cfg["h100_min_uuids"], "B200": cfg["b200_min_uuids"]}.get(model, 2)


def sha256(path: pathlib.Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.exists() else None


# ------------------------------------------------------------------------------------------- statistics

def binom_cdf(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n


@functools.lru_cache(maxsize=None)
def _order_j(n: int, alpha: float) -> int:
    j = 0
    while binom_cdf(j, n) <= alpha / 2:
        j += 1
    return j


def median_interval(values: list[float], alpha: float = 0.01) -> tuple[float, float]:
    """Order-statistic interval for the median: [x_(j), x_(n-j+1)] with P(Bin(n, 1/2) <= j-1) <= alpha/2
    (CPSC 521 scripts/p6_cost.py, with alpha a parameter)."""
    xs = sorted(values)
    n = len(xs)
    j = _order_j(n, alpha)
    if j == 0:
        return xs[0], xs[-1]
    return xs[j - 1], xs[n - j]


def summarize(values: list[float], alpha: float, min_n: int) -> dict | None:
    if len(values) < max(1, min_n):
        return None
    lo, hi = median_interval(values, alpha)
    return {"n": len(values), "median": statistics.median(values), "lo": lo, "hi": hi}


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# --------------------------------------------------------------------------------------------- manifest

def infer_role(name: str) -> str:
    if name in ("aa", "native") or re.fullmatch(r"cold\d+", name):
        return "control"
    if name == "stripped":
        return "anchor"
    if re.fullmatch(r"d[abc]\d+", name):
        return "dose"
    return "placement"


class Manifest:
    def __init__(self, data: dict | None, default_baseline: str = "shipped"):
        self.default_baseline = default_baseline
        self._tiles: dict[tuple[str, str], float | None] = {}
        self.kernels: dict[str, dict] = {}
        self.variants: dict[tuple[str, str], dict] = {}
        self.alias: dict[tuple[str, str], str] = {}
        for k in (data or {}).get("kernels", []):
            self.kernels[k["kernel"]] = k
            for v in k.get("variants", []):
                self.variants[(k["kernel"], v["name"])] = v
                for a in v.get("aliases") or []:
                    self.alias[(k["kernel"], a)] = v["name"]

    def canonical(self, kernel: str, name: str) -> str:
        return self.alias.get((kernel, name), name)

    def entry(self, kernel: str, name: str) -> dict | None:
        return self.variants.get((kernel, name))

    def role(self, kernel: str, name: str) -> str:
        e = self.entry(kernel, name)
        return (e or {}).get("role") or infer_role(name)

    def baseline(self, kernel: str) -> str:
        """The kernel's baseline variant (manifest field; `none` for Figure 2), else the config's."""
        return (self.kernels.get(kernel) or {}).get("baseline") or self.default_baseline

    def clean(self, kernel: str, name: str) -> dict:
        e = self.entry(kernel, name)
        cs = (e or {}).get("clean_sass") or {}
        cls = cs.get("class")
        if cls is None and cs.get("stream") is not None:          # old manifests: stream only
            cls = "clean" if cs["stream"] else "unclean"
        return {"stream": cs.get("stream"), "control": cs.get("control"), "class": cls}

    def sass_class(self, kernel: str, name: str) -> str | None:
        """clean / local / rename / unclean (manifest clean_sass.class); None for controls without an entry
        (aa, native) and without a manifest; 'unknown' for a placement, anchor or dose variant that a loaded manifest does not list."""
        cls = self.clean(kernel, name)["class"]
        if cls is None and self.kernels and self.entry(kernel, name) is None and self.role(kernel, name) != "control":
            return "unknown"
        return cls

    def profiled_operation(self, kernel: str) -> str | None:
        """The operation of the kernel's profiled outputs: that of its first entry named por/pos or carrying a
        por/pos alias that has an operation (P7 keeps the names por/pos on repair rows too); None if none."""
        for v in (self.kernels.get(kernel) or {}).get("variants", []):
            names = {v["name"], *(v.get("aliases") or [])}
            if names & PROFILED and v.get("operation"):
                return v["operation"]
        return None

    def labels(self, kernel: str, name: str) -> list[tuple[str, str]]:
        """(operation, mode label) of a placement and of each of its aliases. A por/pos alias takes its entry's
        operation (repair stays repair); on an entry without one (shipped) the kernel's profiled operation,
        else P6's optimize."""
        out = []
        e = self.entry(kernel, name) or {}
        names = [name] + list(e.get("aliases") or [])
        for i, n in enumerate(names):
            op, mode = (e.get("operation"), e.get("mode")) if i == 0 and e.get("operation") else \
                P6_CODES.get(n, (None, None))
            if i > 0 and n in PROFILED:
                op = e.get("operation") or self.profiled_operation(kernel) or op
            if op is None:
                continue
            prof = n in PROFILED or (i == 0 and e.get("train"))
            out.append((op, f"{op} {mode}" + (" (profiled)" if prof else "")))
        return list(dict.fromkeys(out))

    def cost(self, kernel: str, shape: str, name: str, model: str) -> float | None:
        e = self.entry(kernel, name)
        if e is None and (name in ("aa", "native") or re.fullmatch(r"cold\d+", name)):
            e = self.entry(kernel, self.baseline(kernel))   # controls are copies of the baseline
        if e is None:
            return None
        models = e.get("models") or {}
        m = models.get(shape)
        if m is None and len(models) == 1:
            m = next(iter(models.values()))
        v = (m or {}).get(model)
        return None if v is None else float(v)

    def units(self, kernel: str, shape: str, cfg: dict) -> float | None:
        k = self.kernels.get(kernel) or {}
        upl = k.get("units_per_launch") or {}
        if shape in upl:
            return float(upl[shape])
        upl = (cfg.get("units_per_launch") or {}).get(kernel) or {}
        if shape in upl:
            return float(upl[shape])
        tmn = (cfg.get("tile_mn") or {}).get(kernel)
        dims = shape.split("x")
        if tmn and len(dims) >= 2 and all(d.isdigit() for d in dims):
            return float(math.ceil(int(dims[0]) / tmn[0]) * math.ceil(int(dims[1]) / tmn[1]))
        return self.profile_tiles(kernel, shape)

    def profile_tiles(self, kernel: str, shape: str) -> float | None:
        """P7's units per launch: `tiles` of the P7 profile named by models[shape].profile (baseline first)."""
        key = (kernel, shape)
        if key not in self._tiles:
            self._tiles[key] = None
            k = self.kernels.get(kernel) or {}
            base = self.baseline(kernel)
            for v in sorted(k.get("variants", []), key=lambda v: v["name"] != base):
                prof = ((v.get("models") or {}).get(shape) or {}).get("profile")
                path = ROOT / prof if prof else None
                if path and path.exists():
                    tiles = json.loads(path.read_text()).get("tiles")
                    if tiles:
                        self._tiles[key] = float(tiles)
                        break
        return self._tiles[key]

    def unit_name(self, kernel: str) -> str:
        return (self.kernels.get(kernel) or {}).get("unit") or "unit"


# ------------------------------------------------------------------------------------------- job input

def _walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield path + (str(k),), v
            yield from _walk(v, path + (str(k),))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _walk(v, path + (str(i),))


def _num(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        m = re.match(r"\s*([-+]?\d+(?:\.\d+)?)", v)
        return float(m.group(1)) if m else None
    return None


def parse_env(env: dict) -> dict:
    """Tolerant reader: env.json's key names are agent B's (README §3 lists only the contents)."""
    out = {"name": None, "uuid": None, "sm_count": None, "max_sm_mhz": None, "start_utc": None, "end_utc": None}
    for path, v in _walk(env):
        key = path[-1].lower()
        if out["uuid"] is None and "uuid" in key and isinstance(v, str):
            out["uuid"] = v
        elif out["name"] is None and key in ("name", "gpu_name", "gpu") and isinstance(v, str) and \
                any(t in v for t in ("NVIDIA", "H100", "B200", "GPU")):
            out["name"] = v
        elif out["sm_count"] is None and key in ("sm_count", "multiprocessor_count", "sms") and _num(v):
            out["sm_count"] = int(_num(v))
        elif out["max_sm_mhz"] is None and "max" in key and "sm" in key and ("clock" in key or "clk" in key) \
                and _num(v):
            x = _num(v)
            out["max_sm_mhz"] = x / 1000 if x > 100000 else x            # kHz -> MHz
        elif "utc" in key and isinstance(v, str):
            joined = "/".join(path).lower()
            if out["start_utc"] is None and "start" in joined:
                out["start_utc"] = v
            elif out["end_utc"] is None and "end" in joined:
                out["end_utc"] = v
    return out


def gpu_model(name: str | None, arch: str | None) -> str:
    for m in ("H100", "B200"):
        if name and m in name:
            return m
    return {"sm_90a": "H100", "sm_100a": "B200"}.get(arch or "", name or "unknown")


def parse_smi(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return []
    head = [h.strip().lower() for h in lines[0].split(",")]

    def col(*words):
        for i, h in enumerate(head):
            if all(w in h for w in words):
                return i
        return None

    ix = {"t": col("timestamp"), "sm": col("clocks", "sm"), "mem": col("clocks", "mem"), "temp": col("temp"),
          "power": col("power"), "thr": col("reasons")}
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != len(head):
            continue
        r = {}
        try:
            r["t"] = dt.datetime.strptime(parts[ix["t"]], SMI_FMT) if ix["t"] is not None else None
        except ValueError:
            r["t"] = None
        for k in ("sm", "mem", "temp", "power"):
            r[k] = _num(parts[ix[k]]) if ix[k] is not None else None
        thr = parts[ix["thr"]] if ix["thr"] is not None else ""
        try:
            r["thr"] = int(thr, 16)
        except ValueError:
            r["thr"] = None
        rows.append(r)
    return rows


def parse_utc(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
                SMI_FMT):
        try:
            return dt.datetime.strptime(s.replace("+00:00", ""), fmt)
        except ValueError:
            pass
    return None


@dataclass
class Job:
    path: pathlib.Path
    name: str
    records: list[dict]
    env: dict
    smi: list[dict]
    uuid: str | None
    model: str
    max_sm_mhz: float | None
    sm_count: int | None


def out_dir(p: pathlib.Path) -> pathlib.Path:
    return p if (p / "records.jsonl").exists() else p / "out"


def load_job(p: pathlib.Path) -> Job:
    o = out_dir(p)
    records = [json.loads(ln) for ln in (o / "records.jsonl").read_text().splitlines() if ln.strip()]
    env_raw = json.loads((o / "env.json").read_text()) if (o / "env.json").exists() else {}
    env = parse_env(env_raw)
    rec_uuids = collections.Counter(r.get("gpu_uuid") for r in records if r.get("gpu_uuid"))
    uuid = env["uuid"] or (rec_uuids.most_common(1)[0][0] if rec_uuids else None)
    name = next((r["job"] for r in records if r.get("job")), env_raw.get("job") or p.name)
    arch = next((r.get("arch") for r in records if r.get("arch")), None)
    return Job(p, name, records, env, parse_smi(o / "smi.csv"), uuid, gpu_model(env["name"], arch),
               env["max_sm_mhz"], env["sm_count"])


# ------------------------------------------------------------------------------------------------ units

@dataclass
class Unit:
    job: Job
    case: str
    kernel: str
    arch: str
    harness: str
    shape: str
    seed: object
    L: int
    uuid: str
    rounds: dict[int, dict[str, float]] = field(default_factory=dict)
    pos: dict[int, dict[str, int]] = field(default_factory=dict)
    batches: list[dict] = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    case_rec: dict | None = None
    window_rec: dict | None = None    # run_job.py's `window` record (README §3)
    variants: list[str] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return self.job.model

    @property
    def key(self) -> str:
        return f"{self.job.name}|{self.case}"


def shape_key(case: str, shape) -> str:
    parts = case.split("/")
    if len(parts) >= 3:
        return parts[1]
    return "x".join(str(x) for x in shape or [])


def build_units(jobs: list[Job], man: Manifest, notes: list[str]) -> tuple[list[Unit], dict]:
    """Group batch records into (job, case) units; returns the units and the D8 failures."""
    failed: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    units: list[Unit] = []
    for job in jobs:
        by_case: dict[str, Unit] = {}
        for r in job.records:
            if r.get("rec") != "batch":
                continue
            case = r["case"]
            u = by_case.get(case)
            if u is None:
                u = by_case[case] = Unit(job, case, r["kernel"], r.get("arch", ""), r.get("harness", ""),
                                         shape_key(case, r.get("shape")), r.get("data_seed"), int(r.get("L") or 1),
                                         r.get("gpu_uuid") or job.uuid, dropped={"primer": 0, "round0": 0})
            v = man.canonical(u.kernel, r["variant"])
            if r.get("primer") or r.get("pos", 0) < 0:
                u.dropped["primer"] += 1
                continue
            if int(r["round"]) == 0:
                u.dropped["round0"] += 1
                continue
            rnd = u.rounds.setdefault(int(r["round"]), {})
            if v in rnd:                       # never expected: one batch per variant per round
                rnd[v] = statistics.median([rnd[v], float(r["ms"])])
            else:
                rnd[v] = float(r["ms"])
            u.pos.setdefault(int(r["round"]), {})[v] = int(r.get("pos", -1))
            u.batches.append({**r, "variant": v})
        for r in job.records:
            if r.get("rec") == "case" and r.get("case") in by_case:
                by_case[r["case"]].case_rec = r
            elif r.get("rec") == "window" and r.get("case") in by_case:
                by_case[r["case"]].window_rec = r
            elif r.get("rec") == "case" and r.get("case") not in by_case:
                notes.append(f"{job.name} {r.get('case')}: case record without batches "
                             f"(ok={r.get('ok')}, error={r.get('error')!r})")
            elif r.get("rec") == "check" and r.get("expect") == "exact" and r.get("ok") is False:
                kernel = r.get("kernel") or r["case"].split("/")[0]
                failed[(kernel, man.canonical(kernel, r["variant"]))].append(
                    f"{job.name} {r['case']} ({r.get('phase')})")
        for u in by_case.values():
            u.variants = sorted({v for rnd in u.rounds.values() for v in rnd})
            if u.uuid != job.uuid and job.uuid:
                notes.append(f"{job.name}: batch UUID {u.uuid} differs from env.json UUID {job.uuid}")
            if u.case_rec is None:
                notes.append(f"{job.name} {u.case}: no case record")
            elif u.case_rec.get("stopped_by") not in (None, "rounds"):
                notes.append(f"{job.name} {u.case}: stopped by {u.case_rec.get('stopped_by')} after "
                             f"{u.case_rec.get('rounds_done')} rounds")
            if u.case_rec is not None and u.case_rec.get("ok") is False:
                notes.append(f"{job.name} {u.case}: case record ok=false ({u.case_rec.get('error')!r}); "
                             f"partial batches used")
            units.append(u)
    for (kernel, v), where in sorted(failed.items()):
        notes.append(f"D8: {kernel} `{v}` failed an exact check ({'; '.join(where)}): excluded everywhere")
        for u in units:
            if u.kernel == kernel and v in u.variants:
                u.excluded[v] = "failed exact check"
    return units, {f"{k}|{v}": w for (k, v), w in failed.items()}


def ratios(u: Unit, i: str, j: str) -> list[float]:
    return [rnd[i] / rnd[j] for _, rnd in sorted(u.rounds.items()) if i in rnd and j in rnd]


def dts(u: Unit, i: str, j: str, units_per_launch: float | None) -> list[float]:
    """Per-round Δt of i over j in ns per unit (per launch when units are unknown)."""
    scale = 1e6 / u.L / (units_per_launch or 1.0)
    return [(rnd[i] - rnd[j]) * scale for _, rnd in sorted(u.rounds.items()) if i in rnd and j in rnd]


def verdict(s: dict | None, delta: float) -> str:
    if s is None:
        return "n/a"
    if s["lo"] > 1 + delta:
        return "+"
    if s["hi"] < 1 - delta:
        return "-"
    return "0"


# -------------------------------------------------------------------------------------- per-unit stats

def scoring_set(u: Unit, man: Manifest, cfg: dict) -> list[str]:
    """Correct placements of a scoring SASS class (config scoring_classes) plus the anchor, in manifest
    order (the kernel's baseline first)."""
    order = [v["name"] for v in (man.kernels.get(u.kernel) or {}).get("variants", [])]
    keep = []
    for v in u.variants:
        role = man.role(u.kernel, v)
        if v in u.excluded or role not in ("placement", "anchor"):
            continue
        cls = man.sass_class(u.kernel, v)
        if cls is not None and cls not in cfg["scoring_classes"]:
            continue
        keep.append(v)
    base = man.baseline(u.kernel)
    rank = {v: (0 if v == base else 1, order.index(v) if v in order else 999, v) for v in keep}
    return sorted(keep, key=rank.get)


def unit_stats(u: Unit, man: Manifest, cfg: dict, jobclock: dict) -> dict:
    alpha = 1 - cfg["ci_level"]
    base = man.baseline(u.kernel)
    n_min = cfg["min_rounds"]
    upl = man.units(u.kernel, u.shape, cfg)
    out = {"job": u.job.name, "case": u.case, "kernel": u.kernel, "baseline": base, "unit": man.unit_name(u.kernel), "shape": u.shape, "seed": u.seed,
           "arch": u.arch, "harness": u.harness, "gpu_model": u.model, "uuid": u.uuid, "L": u.L,
           "units_per_launch": upl, "rounds": len(u.rounds), "dropped": u.dropped, "variants": u.variants,
           "excluded": u.excluded, "vs_baseline": {}, "pairs": {}, "flags": []}
    if base not in u.variants or base in u.excluded:
        out["flags"].append("no usable baseline")
        out["delta"] = None
        return out
    # ratio to baseline and Δt for every variant
    for v in u.variants:
        if v == base or v in u.excluded:
            continue
        s = summarize(ratios(u, v, base), alpha, n_min)
        d = summarize(dts(u, v, base, upl), alpha, n_min)
        out["vs_baseline"][v] = {"ratio": s, "dt_ns_unit" if upl else "dt_ns_launch": d}
    # δ
    devs = {c: max(abs(s["lo"] - 1), abs(s["hi"] - 1)) for c in cfg["delta_controls"]
            if (s := (out["vs_baseline"].get(c) or {}).get("ratio"))}
    delta = max([cfg["delta_floor"], *devs.values()])
    out["delta"], out["delta_devs"] = delta, devs
    out["delta_controls_failed"] = sorted(c for c in cfg["delta_controls"] if c in u.excluded)
    for c in out["delta_controls_failed"]:
        out["flags"].append(f"**δ CONTROL `{c}` FAILED ITS OUTPUT CHECK: left out of δ**")
    if not devs:
        out["flags"].append("no delta controls")
    out["too_noisy"] = delta > cfg["delta_ceiling"]
    if out["too_noisy"]:
        out["flags"].append(f"too noisy (δ {delta:.4f} > {cfg['delta_ceiling']})")
    nat = (out["vs_baseline"].get("native") or {}).get("ratio")
    out["native_outside_delta"] = None if nat is None else bool(nat["lo"] < 1 - delta or nat["hi"] > 1 + delta)
    if out["native_outside_delta"]:
        out["flags"].append("native outside δ")
    for v, e in out["vs_baseline"].items():
        e["verdict"] = verdict(e["ratio"], delta)
    # pairs: every scored placement pair, every variant vs baseline, the dose comparisons
    pairs = []
    ss = scoring_set(u, man, cfg)
    for a in range(len(ss)):
        for b in range(a + 1, len(ss)):
            pairs.append((ss[b], ss[a]) if ss[a] == base else (ss[a], ss[b]))
    pairs += [(v, base) for v in out["vs_baseline"]]
    for comp in cfg["dose"].get("comparisons", []):
        i, j = comp["pair"]
        if i in u.variants and j in u.variants and i not in u.excluded and j not in u.excluded:
            pairs.append((i, j))
    for i, j in dict.fromkeys(pairs):
        s = summarize(ratios(u, i, j), alpha, n_min)
        out["pairs"][f"{i}/{j}"] = {"i": i, "j": j, "ratio": s, "verdict": verdict(s, delta)}
    # host-bound
    fr = [b["enqueue_ms"] / b["ms"] for b in u.batches if b.get("enqueue_ms") is not None and b.get("ms")]
    nb = sum(f >= cfg["host_bound_frac"] for f in fr)
    med = statistics.median(fr) if fr else None
    out["host"] = {"batches": len(fr), "host_bound_batches": nb, "median_enqueue_frac": med}
    out["host_bound"] = bool(nb) if cfg["host_bound_rule"] == "any" else bool(med and med >= cfg["host_bound_frac"])
    out["host_influenced"] = bool(not out["host_bound"] and med is not None and med >= cfg["host_influenced_frac"])
    if out["host_bound"]:
        out["flags"].append(f"host-bound ({nb}/{len(fr)} batches, median enqueue/ms {med:.2f}): no claims, "
                            f"not in the geomeans")
    elif out["host_influenced"]:
        out["flags"].append(f"host-influenced (median enqueue/ms {med:.2f})")
    out["aa_position"] = aa_position(u, base, alpha)
    out["position_effect"] = position_effect(u)
    out["clock"] = unit_clock(u, jobclock)
    return out


def aa_position(u: Unit, base: str, alpha: float) -> dict | None:
    if "aa" not in u.variants:
        return None
    before, after = [], []
    for r, rnd in u.rounds.items():
        if "aa" in rnd and base in rnd:
            (before if u.pos[r]["aa"] < u.pos[r][base] else after).append(rnd["aa"] / rnd[base])
    return {"aa_before_baseline": summarize(before, alpha, 1), "aa_after_baseline": summarize(after, alpha, 1)}


def position_effect(u: Unit) -> dict:
    """Median over batches at each position of t ÷ (that variant's median t in this unit)."""
    meds = {v: statistics.median([rnd[v] for rnd in u.rounds.values() if v in rnd]) for v in u.variants}
    by = collections.defaultdict(list)
    for r, rnd in u.rounds.items():
        for v, t in rnd.items():
            by[u.pos[r][v]].append(t / meds[v])
    return {str(p): statistics.median(xs) for p, xs in sorted(by.items())}


def unit_clock(u: Unit, jobclock: dict) -> dict:
    j = jobclock[u.job.name]
    start = end = None
    if u.window_rec:                   # run_job.py's parent-side window (preferred)
        start = parse_utc(u.window_rec.get("start_utc"))
        end = parse_utc(u.window_rec.get("end_utc"))
    elif u.case_rec:
        start = parse_utc(u.case_rec.get("start_utc") or u.case_rec.get("t0_utc"))
        if start is not None and u.case_rec.get("elapsed_s") is not None:
            end = start + dt.timedelta(seconds=float(u.case_rec["elapsed_s"]))
    sm = None
    window = "job"
    if start is not None and end is not None:
        xs = [r["sm"] for r in u.job.smi if r["t"] and start <= r["t"] <= end and r["sm"]]
        if xs:
            sm, window = statistics.mean(xs), "case"
    if sm is None:
        sm = j.get("sm_mean_mhz")
    return {"max_sm_mhz": u.job.max_sm_mhz, "smi_sm_mhz": sm, "smi_window": window,
            "sm_count": u.job.sm_count}


def job_clock(job: Job) -> dict:
    rows = job.smi
    sm = [r["sm"] for r in rows if r["sm"]]
    thr = [r["thr"] for r in rows if r["thr"] is not None]
    nonidle = [t for t in thr if t & ~IDLE_BIT]
    return {"job": job.name, "uuid": job.uuid, "gpu_model": job.model, "max_sm_mhz": job.max_sm_mhz,
            "sm_count": job.sm_count, "samples": len(rows),
            "sm_min_mhz": min(sm) if sm else None, "sm_median_mhz": statistics.median(sm) if sm else None,
            "sm_mean_mhz": statistics.mean(sm) if sm else None, "sm_max_mhz": max(sm) if sm else None,
            "mem_median_mhz": statistics.median([r["mem"] for r in rows if r["mem"]]) if rows else None,
            "temp_max_c": max((r["temp"] for r in rows if r["temp"] is not None), default=None),
            "power_median_w": statistics.median([r["power"] for r in rows if r["power"]]) if rows else None,
            "power_max_w": max((r["power"] for r in rows if r["power"]), default=None),
            "throttle_frac": len(nonidle) / len(thr) if thr else None,
            "throttle_masks": sorted({f"0x{t:x}" for t in nonidle})}


# ------------------------------------------------------------------------------------------ replication

def uuid_verdict(job_verdicts: list[str]) -> str:
    """all-jobs-agree: one UUID's verdict from the verdicts of its jobs."""
    vs = set(job_verdicts)
    if vs == {"+"}:
        return "+"
    if vs == {"-"}:
        return "-"
    if "+" in vs and "-" in vs:
        return "conflict"
    if vs <= {"noisy"}:
        return "noisy"
    return "0"


def d5_claim(per_uuid: dict[str, str], need: int) -> str:
    n_p = sum(v == "+" for v in per_uuid.values())
    n_m = sum(v == "-" for v in per_uuid.values())
    n_c = sum(v == "conflict" for v in per_uuid.values())
    if n_p >= need and n_m == 0 and n_c == 0:
        return "+"
    if n_m >= need and n_p == 0 and n_c == 0:
        return "-"
    return "none"


def marginal(per_job: dict, claim: str, need: int, factor: float) -> bool:
    """S2 layout guard: a D5 claim is marginal unless >= need of the UUIDs carrying its sign have
    |median - 1| >= factor x delta on every one of their jobs."""
    if claim not in ("+", "-"):
        return False
    strong = collections.defaultdict(list)
    for x in per_job.values():
        if x["verdict"] == claim:
            strong[x["uuid"]].append(abs(x["ratio"]["median"] - 1) >= factor * x["delta"])
    return sum(all(v) for v in strong.values()) < need


def replicate(stats: list[dict], cfg: dict) -> dict:
    """(gpu_model, case, pair) -> per-job and per-UUID verdicts and the D5 claim. A case with a host-bound
    unit gets no claim (S6); a claim inside the layout guard is marked marginal (S2)."""
    groups = collections.defaultdict(list)
    for s in stats:
        if s.get("delta") is not None:
            groups[(s["gpu_model"], s["case"])].append(s)
    out = {}
    for (model, case), ss in sorted(groups.items()):
        keys = list(dict.fromkeys(k for s in ss for k in s["pairs"]))
        for k in keys:
            per_job, by_uuid = {}, collections.defaultdict(list)
            for s in ss:
                p = s["pairs"].get(k)
                if p is None:
                    continue
                v = p["verdict"]
                if s["too_noisy"] and not cfg["too_noisy_counts_in_d5"]:
                    v = "noisy"
                per_job[s["job"]] = {"uuid": s["uuid"], "verdict": v, "ratio": p["ratio"], "delta": s["delta"]}
                by_uuid[s["uuid"]].append(v)
            per_uuid = {u: uuid_verdict(vs) for u, vs in by_uuid.items()}
            i, j = k.split("/")
            host_bound = any(s.get("host_bound") for s in ss)
            claim = "none" if host_bound else d5_claim(per_uuid, min_uuids(cfg, model))
            out[f"{model}|{case}|{k}"] = {
                "gpu_model": model, "case": case, "kernel": ss[0]["kernel"], "shape": ss[0]["shape"], "pair": k,
                "i": i, "j": j, "per_job": per_job, "per_uuid": per_uuid,
                "duplicate_uuids": sorted(u for u, vs in by_uuid.items() if len(vs) > 1),
                "claim": claim, "host_bound": host_bound,
                "marginal": marginal(per_job, claim, min_uuids(cfg, model), cfg["marginal_factor"]),
                "any_unit_resolved": any(x["verdict"] in ("+", "-") for x in per_job.values())}
    return out


# ------------------------------------------------------------------------------------ experiment R

def predict(ci: float | None, cj: float | None, tie_band: float) -> str | None:
    """Model prediction for t_i ÷ t_j: '+', '-', 'tie', or None (no cost)."""
    if ci is None or cj is None:
        return None
    lo, hi = sorted((ci, cj))
    if hi == lo or (lo > 0 and hi / lo < tie_band):
        return "tie"
    if lo <= 0 < hi or (lo > 0 and hi / lo >= tie_band):
        return "+" if ci > cj else "-"
    return "tie"      # both non-positive and unequal: not expected; no direction claimed


def classify(pred: str | None, claim: str, any_resolved: bool) -> str:
    """Ordinal (descriptive) pair class. A predicted tie is 'tie violated' when the pair has a D5 claim,
    'tie-inconsistent' when some unit resolves it without a claim, else 'tie-consistent'."""
    if pred is None:
        return "no-prediction"
    if pred == "tie":
        if claim in ("+", "-"):
            return "tie violated"
        return "tie-inconsistent" if any_resolved else "tie-consistent"
    if claim == pred:
        return "concordant"
    if claim in ("+", "-"):
        return "discordant"
    return "unresolved"


def model_holds(rows: list[dict], k64: list[str], min_frac: float, scope: str) -> dict:
    """The plan's ordinal rule, now DESCRIPTIVE only (prereg deviation 9). rows: [{shape, class}] for one
    (gpu, kernel, model)."""
    in_scope = rows if scope == "all" else [r for r in rows if r["shape"] in k64]
    disc = sum(r["class"] == "discordant" for r in in_scope)
    k = [r for r in rows if r["shape"] in k64 and r["class"] in ("concordant", "discordant", "unresolved")]
    conc = sum(r["class"] == "concordant" for r in k)
    if not k:
        verdict_ = "vacuous"
    else:
        verdict_ = "holds" if disc == 0 and conc >= min_frac * len(k) else "fails"
    return {"verdict": verdict_, "discordant": disc, "directional_k64": len(k), "concordant_k64": conc}


def experiment_of(cfg: dict, kernel: str, shape: str) -> str:
    """'F' for the f_scoring kernel and shapes, 'R' for a k64_shapes kernel, else 'other'."""
    f = cfg.get("f_scoring") or {}
    if kernel == f.get("kernel") and shape in (f.get("shapes") or []):
        return "F"
    return "R" if kernel in (cfg.get("k64_shapes") or {}) else "other"


# ------------------------------------------------------------- anchor-calibrated quantitative verdicts (M1)

def calib_specs(cfg: dict, man: Manifest) -> list[dict]:
    """R: per k64 kernel, anchor `stripped`, reference `shipped`, ratios measured against the reference.
    F: anchor `none` (fig2's baseline), reference `rr`, ratios measured against the anchor."""
    rv = cfg["r_verdict"]
    out = []
    for kernel, shapes in (cfg.get("k64_shapes") or {}).items():
        out.append({"experiment": "R", "kernel": kernel, "shapes": list(shapes),
                    "descriptive_shapes": list((rv.get("descriptive_shapes") or {}).get(kernel) or []),
                    "gpu_models": list(cfg["score_gpu_models"]), "anchor": rv["anchor"],
                    "reference": rv["reference"], "frame": "reference"})
    f = cfg.get("f_scoring") or {}
    if f.get("kernel") and f.get("reference"):
        out.append({"experiment": "F", "kernel": f["kernel"], "shapes": list(f.get("shapes") or []),
                    "descriptive_shapes": [], "gpu_models": list(f.get("gpu_models") or []),
                    "anchor": f.get("anchor") or man.baseline(f["kernel"]), "reference": f["reference"],
                    "frame": "anchor"})
    return out


def rho_coef(c_v: float | None, c_ref: float | None, frame: str) -> float | None:
    """k in rho = 1 + f k. Reference frame (R): rho = t_v / t_ref, k = c_v / c_ref - 1, f = 1 - t_A / t_ref.
    Anchor frame (F): rho = t_v / t_A, k = c_v / c_ref, f = t_ref / t_A - 1. Both are the linear model
    t_v = t_A + beta c_v with the anchor's cost 0, calibrated by the measured anchor-reference gap."""
    if c_v is None or c_ref is None or c_ref == 0:
        return None
    return c_v / c_ref - (1.0 if frame == "reference" else 0.0)


def rho_interval(k: float, f: dict) -> dict:
    """f's interval carried into rho by its endpoints (rho is linear in f): [1 + min(k f_lo, k f_hi),
    1 + max(...)]; f's median gives rho's point value."""
    a, b = k * f["lo"], k * f["hi"]
    return {"median": 1 + k * f["median"], "lo": 1 + min(a, b), "hi": 1 + max(a, b)}


def unit_calibration(u: Unit, st: dict, man: Manifest, cfg: dict, spec: dict, models: list[str]) -> dict | None:
    """One (job, case) of an R/F kernel: f with its interval, the anchor's resolution against the reference,
    and every placement's measured ratio, rho_m and consistency (all scoring-class placements; the class
    filter is applied when aggregating)."""
    A, ref, frame = spec["anchor"], spec["reference"], spec["frame"]
    if st.get("delta") is None or any(v not in u.variants or v in u.excluded for v in (A, ref)):
        return None
    alpha = 1 - cfg["ci_level"]
    n_min = cfg["min_rounds"]
    delta = st["delta"]
    if frame == "reference":
        x = summarize(ratios(u, A, ref), alpha, n_min)
        f = None if x is None else {"median": 1 - x["median"], "lo": 1 - x["hi"], "hi": 1 - x["lo"]}
        denom = ref
    else:
        x = summarize(ratios(u, ref, A), alpha, n_min)
        f = None if x is None else {"median": x["median"] - 1, "lo": x["lo"] - 1, "hi": x["hi"] - 1}
        denom = A
    # the anchor's resolution against the reference, oriented as A vs ref ('-' = anchor faster)
    p = st["pairs"].get(f"{A}/{ref}")
    av = p["verdict"] if p else {"+": "-", "-": "+"}.get((st["pairs"].get(f"{ref}/{A}") or {}).get("verdict"), "0")
    if st["too_noisy"] and not cfg["too_noisy_counts_in_d5"]:
        av = "noisy"
    # MF1: the anchor (or F's reference) is a cubin with its own layout effect: widen f's interval by ±δ of
    # this job before carrying it into ρ; the raw interval is kept for the table
    fw = None if f is None else {"median": f["median"], "lo": f["lo"] - delta, "hi": f["hi"] + delta}
    mf = cfg["marginal_factor"]
    out = {"job": st["job"], "uuid": st["uuid"], "case": st["case"], "shape": st["shape"], "delta": delta,
           "too_noisy": st["too_noisy"], "f": f, "f_widened": fw, "anchor_verdict": av, "placements": {}}
    for v in u.variants:
        if v in (A, ref) or v in u.excluded or man.role(u.kernel, v) != "placement":
            continue
        meas = summarize(ratios(u, v, denom), alpha, n_min)
        e = {"sass_class": man.sass_class(u.kernel, v), "measured": meas, "models": {}}
        for m in models:
            k = rho_coef(man.cost(u.kernel, u.shape, v, m), man.cost(u.kernel, u.shape, ref, m), frame)
            if k is None or f is None or meas is None:
                e["models"][m] = {"k": k, "rho": None, "verdict": "n/a"}
                continue
            rho = rho_interval(k, fw)
            hit = meas["lo"] - delta <= rho["hi"] and meas["hi"] + delta >= rho["lo"]
            hit_m = meas["lo"] - mf * delta <= rho["hi"] and meas["hi"] + mf * delta >= rho["lo"]
            vd = "noisy" if st["too_noisy"] and not cfg["too_noisy_counts_in_d5"] else \
                ("consistent" if hit else "marginally inconsistent" if hit_m else "inconsistent")
            e["models"][m] = {"k": k, "rho": rho, "verdict": vd}
        out["placements"][v] = e
    return out


def _uuid_consistency(vs: list[str], lenient: bool = False) -> str:
    """all-jobs-agree over the jobs (and seeds) of one UUID at one shape. 'marginally inconsistent' (SF1)
    counts as inconsistent, or as consistent when lenient."""
    s = {("consistent" if lenient else "inconsistent") if v == "marginally inconsistent" else v for v in vs}
    if s == {"consistent"}:
        return "consistent"
    if s == {"inconsistent"}:
        return "inconsistent"
    if s <= {"noisy"}:
        return "noisy"
    if s <= {"n/a"}:
        return "n/a"
    return "mixed"


def calibrated_verdicts(calib: dict[str, dict], man: Manifest, cfg: dict, classes: list[str]) -> list[dict]:
    """Per experiment, GPU model, kernel and model: holds / fails / not discriminated / uninformative, with the
    per-placement, per-shape table. Only placements whose SASS class is in `classes` are scored."""
    rv = cfg["r_verdict"]
    need_u, need_s = rv["min_uuids"], rv["min_shapes"]
    main = list(rv["models"])
    sens = [m for m in cfg.get("sensitivity_models") or [] if m not in main]
    out = []
    for spec in calib_specs(cfg, man):
        for gm in spec["gpu_models"]:
            units = [c for c in calib.values() if c["kernel"] == spec["kernel"] and c["gpu_model"] == gm
                     and c["experiment"] == spec["experiment"]]
            if not units:
                continue
            shapes = spec["shapes"] + [s for s in spec["descriptive_shapes"] if s not in spec["shapes"]]
            shape_rows = {}
            for shape in shapes:
                us = [c for c in units if c["shape"] == shape]
                if not us:
                    continue
                by_u = collections.defaultdict(list)
                for c in us:
                    by_u[c["uuid"]].append(c["anchor_verdict"])
                per_uuid = {x: uuid_verdict(vs) for x, vs in by_u.items()}
                claim = d5_claim(per_uuid, min_uuids(cfg, gm))
                fs = {f'{c["job"]}|{c["case"]}': {"uuid": c["uuid"], "f": c["f"]} for c in us}
                plc = {}
                names = list(dict.fromkeys(v for c in us for v in c["placements"]))
                for v in names:
                    cls = man.sass_class(spec["kernel"], v)
                    if cls is not None and cls not in classes:
                        continue
                    row = {"sass_class": cls, "per_job": {}, "models": {}}
                    for c in us:
                        e = c["placements"].get(v)
                        if e:
                            row["per_job"][f'{c["job"]}|{c["case"]}'] = {"uuid": c["uuid"], "measured": e["measured"],
                                                        "delta": c["delta"], "models": e["models"]}
                    for m in main + sens:
                        vv = collections.defaultdict(list)
                        for x in row["per_job"].values():
                            vv[x["uuid"]].append(x["models"][m]["verdict"])
                        pu = {x: _uuid_consistency(vs) for x, vs in vv.items()}
                        pl = {x: _uuid_consistency(vs, True) for x, vs in vv.items()}
                        row["models"][m] = {"per_uuid": pu,
                                            "n_consistent": sum(x == "consistent" for x in pu.values()),
                                            "n_inconsistent": sum(x == "inconsistent" for x in pu.values()),
                                            "n_consistent_lenient": sum(x == "consistent" for x in pl.values()),
                                            "n_inconsistent_lenient": sum(x == "inconsistent" for x in pl.values()),
                                            "no_prediction": all(x == "n/a" for x in pu.values())}
                    plc[v] = row
                shape_rows[shape] = {"anchor_per_uuid": per_uuid, "anchor_claim": claim,
                                     "informative": claim == "-", "verdict_shape": shape in spec["shapes"],
                                     "f": fs, "placements": plc}
            res = {"experiment": spec["experiment"], "gpu_model": gm, "kernel": spec["kernel"],
                   "anchor": spec["anchor"], "reference": spec["reference"], "frame": spec["frame"],
                   "classes": list(classes), "shapes": shape_rows, "models": {}}
            vshapes = spec["shapes"]
            uninf = [s for s in vshapes if not (shape_rows.get(s) or {}).get("informative")]
            informative = [s for s in vshapes if s not in uninf]
            kernel_uninf = len(uninf) >= rv["uninformative_shapes"]
            scored_any = any(shape_rows[s]["placements"] for s in vshapes if s in shape_rows)
            for m in main + sens:
                per_p, left = {}, []
                names = list(dict.fromkeys(v for s in informative for v in shape_rows[s]["placements"]))
                for v in names:
                    rows = [shape_rows[s]["placements"].get(v) for s in informative]
                    if all(r is None or r["models"][m]["no_prediction"] for r in rows):
                        left.append(v)
                        continue
                    x = {}
                    for sfx in ("", "_lenient"):
                        cons = [s for s, r in zip(informative, rows)
                                if r and r["models"][m]["n_consistent" + sfx] >= need_u]
                        inc = [s for s, r in zip(informative, rows)
                               if r and r["models"][m]["n_inconsistent" + sfx] >= need_u]
                        x.update({"consistent_shapes" + sfx: cons, "inconsistent_shapes" + sfx: inc,
                                  "ok" + sfx: len(cons) >= need_s and not inc})
                    per_p[v] = x
                if not scored_any:
                    vd = "no data"
                elif kernel_uninf:
                    vd = "uninformative"
                elif not per_p:
                    vd = "no data"
                elif all(x["ok"] for x in per_p.values()):
                    vd = "holds"
                elif all(x["ok_lenient"] for x in per_p.values()):
                    vd = "fails, marginal (may be layout)"      # SF1: fails only through marginal inconsistencies
                else:
                    vd = "fails"
                res["models"][m] = {"verdict": vd, "sensitivity": m in sens, "placements": per_p,
                                    "no_prediction": left, "uninformative_shapes": uninf}
            holding = [m for m in main if res["models"][m]["verdict"] == "holds"]
            if len(holding) > 1:
                for m in holding:
                    res["models"][m]["verdict"] = "not discriminated"
            res["summary"] = ("no data" if all(res["models"][m]["verdict"] == "no data" for m in main) else
                              "uninformative" if kernel_uninf else
                              "not discriminated" if len(holding) > 1 else
                              f"{holding[0]} holds" if holding else "no main model holds")
            out.append(res)
    return out


def calibrate(units: list[Unit], stats: dict[str, dict], man: Manifest, cfg: dict) -> dict[str, dict]:
    """unit key -> unit_calibration, for the R and F kernels at their verdict and descriptive shapes."""
    models = list(dict.fromkeys(list(cfg["r_verdict"]["models"]) + list(cfg.get("sensitivity_models") or [])))
    out = {}
    for u in units:
        for spec in calib_specs(cfg, man):
            if u.kernel != spec["kernel"] or u.model not in spec["gpu_models"] or \
                    u.shape not in spec["shapes"] + spec["descriptive_shapes"]:
                continue
            c = unit_calibration(u, stats[u.key], man, cfg, spec, models)
            if c is not None:
                c.update(experiment=spec["experiment"], kernel=u.kernel, gpu_model=u.model)
                out[u.key] = c
    return out


def score_models(rep: dict, man: Manifest, cfg: dict, scored: dict[tuple, set], calib: dict | None = None) -> dict:
    """The ordinal pair table (DESCRIPTIVE): classes per pair and model, the 'tie violated' and 'null vs
    predicted effect' marks, and the plan's ordinal 'holds' rule kept as a descriptive summary."""
    calib = calib or {}
    models = list(cfg["models"]) + list(cfg.get("sensitivity_models") or [])
    f = cfg.get("f_scoring") or {}
    fac = cfg["r_verdict"]["null_effect_factor"]
    specs = {(s["experiment"], s["kernel"]): s for s in calib_specs(cfg, man)}
    pairs_out, holds, f_holds = [], {}, {}
    for key, r in rep.items():
        exp = experiment_of(cfg, r["kernel"], r["shape"])
        if exp == "F" and r["gpu_model"] not in (f.get("gpu_models") or []):
            continue
        if exp != "F" and r["gpu_model"] not in cfg["score_gpu_models"]:
            continue
        ss = scored.get((r["gpu_model"], r["case"]), set())
        if r["i"] not in ss or r["j"] not in ss:
            continue
        spec = specs.get((exp, r["kernel"]))
        row = {"experiment": exp, "gpu_model": r["gpu_model"], "kernel": r["kernel"], "shape": r["shape"],
               "case": r["case"], "pair": r["pair"], "claim": r["claim"], "marginal": r.get("marginal", False),
               "per_uuid": r["per_uuid"], "models": {}}
        for m in models:
            ci = man.cost(r["kernel"], r["shape"], r["i"], m)
            cj = man.cost(r["kernel"], r["shape"], r["j"], m)
            p = predict(ci, cj, cfg["tie_band"])
            x = {"cost_i": ci, "cost_j": cj, "predicted": p,
                 "class": classify(p, r["claim"], r["any_unit_resolved"]), "null_vs_effect": False}
            if p in ("+", "-") and spec:
                x["null_vs_effect"] = _null_vs_effect(r, spec, man, calib, m, fac, min_uuids(cfg, r["gpu_model"]))
            row["models"][m] = x
        pairs_out.append(row)
    for gm in cfg["score_gpu_models"]:
        for kernel, k64 in (cfg.get("k64_shapes") or {}).items():
            rows = [p for p in pairs_out if p["gpu_model"] == gm and p["kernel"] == kernel and p["experiment"] == "R"]
            if not rows:
                continue
            for m in models:
                h = model_holds([{"shape": p["shape"], "class": p["models"][m]["class"]} for p in rows], k64,
                                cfg["holds_min_concordant_frac"], cfg["holds_discordant_scope"])
                h["classes"] = dict(collections.Counter(p["models"][m]["class"] for p in rows))
                h["sensitivity"] = m not in cfg["models"]
                holds[f"{gm}|{kernel}|{m}"] = {"gpu_model": gm, "kernel": kernel, "model": m, **h}
    for gm in f.get("gpu_models") or []:       # experiment F: the same rule over its own shapes, kept apart
        rows = [p for p in pairs_out if p["gpu_model"] == gm and p["experiment"] == "F"]
        if not rows:
            continue
        for m in models:
            h = model_holds([{"shape": p["shape"], "class": p["models"][m]["class"]} for p in rows], f["shapes"],
                            cfg["holds_min_concordant_frac"], "all")
            h["classes"] = dict(collections.Counter(p["models"][m]["class"] for p in rows))
            h["sensitivity"] = m not in cfg["models"]
            f_holds[f"{gm}|{f['kernel']}|{m}"] = {"gpu_model": gm, "kernel": f["kernel"], "model": m, **h}
    return {"pairs": pairs_out, "holds": holds, "f_holds": f_holds}


def _null_vs_effect(r: dict, spec: dict, man: Manifest, calib: dict, m: str, fac: float, need: int) -> bool:
    """A directional pair whose interval lies inside [1 - delta, 1 + delta] on >= need UUIDs (every job of the
    UUID) while the calibrated model predicts |rho_m(i) / rho_m(j) - 1| >= fac x delta there."""
    c_ref = man.cost(r["kernel"], r["shape"], spec["reference"], m)
    ki = rho_coef(man.cost(r["kernel"], r["shape"], r["i"], m), c_ref, spec["frame"])
    kj = rho_coef(man.cost(r["kernel"], r["shape"], r["j"], m), c_ref, spec["frame"])
    if ki is None or kj is None:
        return False
    hit = collections.defaultdict(list)
    for job, x in (r.get("per_job") or {}).items():
        c = calib.get(f"{job}|{r['case']}")
        q, d = x["ratio"], x["delta"]
        if c is None or c["f"] is None or q is None or x["verdict"] == "noisy":
            hit[x["uuid"]].append(False)
            continue
        fm = c["f"]["median"]
        rho = (1 + fm * ki) / (1 + fm * kj)
        hit[x["uuid"]].append(q["lo"] >= 1 - d and q["hi"] <= 1 + d and abs(rho - 1) >= fac * d)
    return sum(all(v) for v in hit.values()) >= need


# ------------------------------------------------------------------------------------------------- dose

def dose_analysis(units: list[Unit], stats: dict[str, dict], man: Manifest, cfg: dict) -> list[dict]:
    """Per (job, case) of the dose kernel at the dose shapes: per-round fits, slopes, comparisons and the
    placements' predicted against measured Δt (all per round, then median and interval over rounds)."""
    dcfg = cfg["dose"]
    alpha = 1 - cfg["ci_level"]
    n_min = cfg["min_rounds"]
    pa = dcfg.get("predict") or {}
    out = []
    for u in units:
        st = stats[u.key]
        if u.kernel != dcfg["kernel"] or u.shape not in dcfg["shapes"] or st.get("delta") is None:
            continue
        base = man.baseline(u.kernel)
        upl = man.units(u.kernel, u.shape, cfg)
        scale = 1e6 / u.L / (upl or 1.0)
        ref = {m: man.cost(u.kernel, u.shape, base, m) for m in ("count", "rounds")}

        def dx(v: str, m: str) -> float | None:
            c = man.cost(u.kernel, u.shape, v, m)
            return None if c is None or ref[m] is None else c - ref[m]

        def fit_ok(v: str) -> bool:
            cls = man.sass_class(u.kernel, v)
            return cls is None or cls in cfg["scoring_classes"]

        present = {a: [v for v in vs if v in u.variants and v not in u.excluded
                       and dx(v, "count") is not None and dx(v, "rounds") is not None]
                   for a, vs in dcfg["arms"].items()}
        arms = {a: [v for v in vs if fit_ok(v)] for a, vs in present.items()}
        left_out = sorted(v for vs in present.values() for v in vs if not fit_ok(v))
        allv = [v for vs in arms.values() for v in vs]
        targets = [v for v in scoring_set(u, man, cfg)
                   if v != base and dx(v, "count") is not None and dx(v, "rounds") is not None]
        slopes_r = collections.defaultdict(list)
        meas = collections.defaultdict(list)
        preds = collections.defaultdict(lambda: collections.defaultdict(list))
        for _, rnd in sorted(u.rounds.items()):
            if base not in rnd:
                continue
            y = {v: (t - rnd[base]) * scale for v, t in rnd.items()}
            fit = _round_fits(y, arms, allv, dx)
            for k, s in fit.items():
                if k == "combined":
                    if s is not None:
                        slopes_r["combined|rounds"].append(s[0])
                        slopes_r["combined|count"].append(s[1])
                elif s is not None:
                    slopes_r[k].append(s)
            for v in targets:
                if v not in y:
                    continue
                dc, dr = dx(v, "count"), dx(v, "rounds")
                p = {"count": fit.get(f"{pa.get('count')}|count"), "rounds": fit.get(f"{pa.get('rounds')}|rounds"),
                     "combined": fit.get("combined")}
                if None in (p["count"], p["rounds"], p["combined"]):
                    continue     # predictions and measurements stay aligned round by round
                meas[v].append(y[v])
                preds[v]["count"].append(p["count"] * dc)
                preds[v]["rounds"].append(p["rounds"] * dr)
                preds[v]["combined"].append(p["combined"][0] * dr + p["combined"][1] * dc)
        clk = st["clock"]
        to_cyc = {c: (clk[f"{c}_sm_mhz"] or 0) * 1e-3 * (clk["sm_count"] or 0) for c in ("max", "smi")}
        slopes = {}
        for k, xs in slopes_r.items():
            s = summarize(xs, alpha, n_min)
            if s:
                for c in ("max", "smi"):
                    s[f"cycles_{c}_clock"] = {x: s[x] * to_cyc[c] for x in ("median", "lo", "hi")} if to_cyc[c] \
                        else None
            slopes[k] = s
        doses = {v: {"arm": a, "d_count": dx(v, "count"), "d_rounds": dx(v, "rounds"),
                     "clean_stream": man.clean(u.kernel, v)["stream"], "sass_class": man.sass_class(u.kernel, v),
                     "dt": (st["vs_baseline"].get(v) or {}).get("dt_ns_unit" if upl else "dt_ns_launch")}
                 for a, vs in arms.items() for v in vs}
        comps = []
        for comp in dcfg.get("comparisons", []):
            i, j = comp["pair"]
            p = st["pairs"].get(f"{i}/{j}")
            if p is None:
                continue
            diff = summarize([(rnd[i] - rnd[j]) * scale for rnd in u.rounds.values() if i in rnd and j in rnd],
                             alpha, n_min)
            comps.append({"name": comp["name"], "pair": [i, j], "ratio": p["ratio"], "verdict": p["verdict"],
                          "dt_diff_ns_unit": diff,
                          "dt_i": (doses.get(i) or {}).get("dt"), "dt_j": (doses.get(j) or {}).get("dt")})
        rhos = {key: _dose_rho(u, dcfg.get(key), key == "rho", scale, fit_ok, alpha, n_min)
                for key in ("rho", "rho_side") if dcfg.get(key)}
        predictions = {}
        for v in targets:
            e = {"d_count": dx(v, "count"), "d_rounds": dx(v, "rounds"), "measured": summarize(meas[v], alpha, n_min)}
            for name, pr in preds[v].items():
                e[f"pred_{name}"] = summarize(pr, alpha, n_min)
                diff = summarize([m - p for m, p in zip(meas[v], pr)], alpha, n_min)
                e[f"diff_{name}"] = diff
                e[f"agrees_{name}"] = None if diff is None else bool(diff["lo"] <= 0 <= diff["hi"])
            predictions[v] = e
        out.append({"job": u.job.name, "uuid": u.uuid, "gpu_model": u.model, "case": u.case, "shape": u.shape,
                    "units_per_launch": upl,
                    "unit": f"ns per {man.unit_name(u.kernel)}" if upl else "ns per launch",
                    "slopes": slopes, "doses": doses, "comparisons": comps, "predictions": predictions,
                    "rho": rhos, "too_noisy": st["too_noisy"],
                    "predict_arms": pa, "left_out_of_fits": left_out})
    return out


def _dose_rho(u: Unit, spec: dict | None, with_bands: bool, scale: float, fit_ok, alpha: float,
              n_min: int) -> dict | None:
    """rho = [dt(n0) - dt(n1)] / [dt(d0) - dt(d1)] per round (the baseline cancels), median over rounds with
    the order-statistic interval. Defined only if the denominator's own interval lies above 0."""
    if not spec:
        return None
    (n0, n1), (d0, d1) = spec["numerator"], spec["denominator"]
    if any(v not in u.variants or v in u.excluded or not fit_ok(v) for v in (n0, n1, d0, d1)):
        return {"rho": None, "defined": False, "band": None, "missing": True}
    num, den = [], []
    for _, rnd in sorted(u.rounds.items()):
        if all(v in rnd for v in (n0, n1, d0, d1)):
            num.append((rnd[n0] - rnd[n1]) * scale)
            den.append((rnd[d0] - rnd[d1]) * scale)
    r = summarize([a / b for a, b in zip(num, den) if b != 0], alpha, n_min)
    den_s = summarize(den, alpha, n_min)
    defined = r is not None and den_s is not None and den_s["lo"] > 0
    band = None
    if with_bands and defined:
        band = next((name for name, (lo, hi) in spec["bands"].items() if lo <= r["lo"] and r["hi"] <= hi),
                    "neither")
    return {"rho": r, "numerator_ns": summarize(num, alpha, n_min), "denominator_ns": den_s, "defined": defined,
            "band": band, "rounds_den_nonpositive": sum(b <= 0 for b in den), "missing": False}


def dose_verdict(dose: list[dict], cfg: dict) -> dict:
    """M6/MF3: per GPU model, rho_dose's band per UUID at each dose shape (jobs of one UUID must agree; a UUID
    with e.g. one too-noisy and one banded job is 'mixed'); a band is replicated at a shape when >= min_uuids
    UUIDs give it and none gives the other band. The verdict is a band replicated at every dose shape, else
    'neither' (with the reason; a measured but undefined rho, denominator not above 0, is 'neither' too).
    'no data' only when no unit measured the four variants over >= min_rounds rounds."""
    dcfg = cfg["dose"]
    rho_cfg = dcfg.get("rho") or {}
    bands = list(rho_cfg.get("bands") or {})
    den_name = "Δt({}) − Δt({})".format(*(rho_cfg.get("denominator") or ["?", "?"]))

    def measured(d):
        r = (d.get("rho") or {}).get("rho") or {}
        return bool(r) and not r.get("missing") and r.get("denominator_ns") is not None

    out = {}
    for gm in sorted({d["gpu_model"] for d in dose}):
        ds = [d for d in dose if d["gpu_model"] == gm]
        per_shape = {}
        for shape in dcfg["shapes"]:
            by_u = collections.defaultdict(list)
            for d in ds:
                if d["shape"] != shape or not measured(d):
                    continue
                r = d["rho"]["rho"]
                lab = "noisy" if d["too_noisy"] and not cfg["too_noisy_counts_in_d5"] else \
                    (r.get("band") if r.get("defined") else "undefined")
                by_u[d["uuid"]].append(lab)
            pu = {x: vs[0] if len(set(vs)) == 1 else "mixed" for x, vs in by_u.items()}
            rep_ = [b for b in bands if sum(v == b for v in pu.values()) >= min_uuids(cfg, gm)
                    and not any(v in bands and v != b for v in pu.values())]
            nei = sum(v == "neither" for v in pu.values()) >= min_uuids(cfg, gm)
            per_shape[shape] = {"per_uuid": pu, "replicated": rep_[0] if rep_ else ("neither" if nei else None)}
        if not any(measured(d) for d in ds):
            out[gm] = {"verdict": "no data", "reason": "the four ρ_dose variants are missing or below min_rounds "
                       "on every unit", "shapes": per_shape}
            continue
        undef = [d for d in ds if measured(d) and not d["rho"]["rho"].get("defined")
                 and not (d["too_noisy"] and not cfg["too_noisy_counts_in_d5"])]
        undef_txt = f"ρ_dose undefined: {den_name} not above 0 (" + "; ".join(
            f"{d['job']} {d['shape']}: {d['rho']['rho']['denominator_ns']['median']:.4g} "
            f"[{d['rho']['rho']['denominator_ns']['lo']:.4g}, {d['rho']['rho']['denominator_ns']['hi']:.4g}] ns/unit"
            for d in undef) + ")"
        labs = [per_shape[s]["replicated"] for s in dcfg["shapes"]]
        if labs and labs[0] in bands and all(x == labs[0] for x in labs):
            v, why = labs[0], f"{labs[0]} replicated at every dose shape"
        elif labs and all(x == "neither" for x in labs):
            v, why = "neither", "interval in neither band, replicated at every dose shape"
        elif undef and all(set(sh["per_uuid"].values()) <= {"undefined", "noisy"} for sh in per_shape.values()):
            v, why = "neither", undef_txt
        else:
            v, why = "neither", "no band replicated at every dose shape (" + ", ".join(
                f"{s}: {per_shape[s]['replicated'] or 'not replicated'}" for s in dcfg["shapes"]) + ")"
            if undef:
                why += "; " + undef_txt
        out[gm] = {"verdict": v, "reason": why, "shapes": per_shape}
    return out


def _round_fits(y: dict, arms: dict, allv: list[str], dx) -> dict:
    """One round's fits: per arm and x in {count, rounds}, the through-origin slope Σxy/Σx²; 'combined' =
    least squares of y on (Δrounds, Δcount) over every dose variant (None when rank-deficient)."""
    fit = {}
    for a, vs in arms.items():
        vs_r = [v for v in vs if v in y]
        for m in ("count", "rounds"):
            xs = [dx(v, m) for v in vs_r]
            den = sum(x * x for x in xs)
            fit[f"{a}|{m}"] = sum(x * y[v] for x, v in zip(xs, vs_r)) / den if vs_r and den > 0 else None
    vs_r = [v for v in allv if v in y]
    fit["combined"] = None
    if len(vs_r) >= 2:
        X = np.array([[dx(v, "rounds"), dx(v, "count")] for v in vs_r], dtype=float)
        if np.linalg.matrix_rank(X) == 2:
            coef = np.linalg.lstsq(X, np.array([y[v] for v in vs_r]), rcond=None)[0]
            fit["combined"] = (float(coef[0]), float(coef[1]))
    return fit


# ------------------------------------------------------------------------------------- K table, geomeans

def delta_fences(man: Manifest, kernel: str, shape: str, cfg: dict) -> float | None:
    """M5: the most fence executions per unit any delta control adds over the baseline (manifest count of
    cold1/2/4 minus the baseline's); None when no control adds any (the padding never runs)."""
    c0 = man.cost(kernel, shape, man.baseline(kernel), "count")
    adds = []
    for c in cfg["delta_controls"]:
        if man.entry(kernel, c) is None:
            continue
        x = man.cost(kernel, shape, c, "count")
        if x is not None and c0 is not None and x - c0 > 0:
            adds.append(x - c0)
    return max(adds) if adds else None


def class_word(cls: str | None) -> str:
    return CLASS_WORD.get(cls, cls or "no class")


def resolution(r: dict | None, need: int) -> dict:
    """MF2: how a pair without a D5 claim stands: distinct UUIDs n, UUIDs with a resolving job k, and the GPU
    model's min-UUIDs."""
    if not r:
        return {"n": 0, "k": 0, "need": need}
    k = {x["uuid"] for x in r["per_job"].values() if x["verdict"] in ("+", "-")}
    return {"n": len(r["per_uuid"]), "k": len(k), "need": need}


def wording(role: str, correct: bool, cls: str | None, claim: str, variant: str, base: str, cfg: dict,
            marginal_: bool = False, host: str | None = None, fence_n: float | None = None,
            unit: str = "unit", res_: dict | None = None) -> str:
    """D7: 'speedup'/'slowdown' only for correct, D5-replicated, not host-bound placements of a claim class,
    always with the class (S1); marginal claims say so (S2); nulls against a delta that contains fences say
    that (M5); host-influenced cases are labelled (S6)."""
    if variant == base:
        return "baseline"
    tail = "; host-influenced" if host == "host-influenced" else ""
    marg = ", marginal (may be layout)" if marginal_ and claim in ("+", "-") else ""
    if host == "host-bound":
        return "host-bound (no claim)"
    # MF2: a pair without a claim is a null only when no unit resolves it
    unrep = None
    if res_ is not None and claim not in ("+", "-"):
        if res_["n"] < res_["need"]:
            unrep = "single-GPU, no D5 claims"
        elif res_["k"]:
            unrep = f"resolved on {res_['k']} of {res_['n']} UUIDs, not replicated (no D5 claim)"
    if role == "anchor":
        return {"-": "anchor: faster (not a speedup)", "+": "anchor: slower"}.get(
            claim, f"anchor: {unrep}" if unrep else "anchor: no resolved difference") + marg + tail
    if role in ("control", "dose"):
        return {"-": f"{role}: faster", "+": f"{role}: slower"}.get(claim, f"{role}: no resolved difference") \
            + marg + tail
    if not correct:
        return "excluded (failed check)"
    null = unrep or ("no resolved difference" if fence_n is None else
                     (f"not resolved against a δ that itself contains up to {fence_n:g} fence executions per "
                      f"{unit}; no statement that placement does not matter"))
    if cls == "unknown":
        return {"-": "faster, not in the manifest (no claim)", "+": "slower, not in the manifest (no claim)"}.get(
            claim, f"{null} (not in the manifest)") + tail
    if cls is not None and cls not in cfg["claim_classes"]:
        return {"-": f"faster, codegen changed ({class_word(cls)}; not attributed to fences)",
                "+": f"slower, codegen changed ({class_word(cls)}; not attributed to fences)"}.get(
            claim, f"{null} (codegen changed: {class_word(cls)})") + marg + tail
    if claim in ("+", "-"):
        w = "speedup" if claim == "-" else "slowdown"
        return f"{w} (D5; {class_word(cls)}){marg}{tail}"
    return null + tail


def k_table(stats: list[dict], rep: dict, man: Manifest, cfg: dict, failed: dict) -> list[dict]:
    groups = collections.defaultdict(list)
    for s in stats:
        groups[(s["gpu_model"], s["kernel"], s["case"])].append(s)
    rows = []
    for (gm, kernel, case), ss in sorted(groups.items()):
        shape = ss[0]["shape"]
        base = man.baseline(kernel)
        fence_n = delta_fences(man, kernel, shape, cfg)
        host = "host-bound" if any(s.get("host_bound") for s in ss) else \
            "host-influenced" if any(s.get("host_influenced") for s in ss) else None
        variants = list(dict.fromkeys(v for s in ss for v in s["variants"]))
        order = [v["name"] for v in (man.kernels.get(kernel) or {}).get("variants", [])]
        variants.sort(key=lambda v: (v != base, order.index(v) if v in order else 999, v))
        for v in variants:
            role = man.role(kernel, v)
            correct = f"{kernel}|{v}" not in failed
            clean = man.clean(kernel, v)
            per_uuid = []
            dtv, cyc_max, cyc_smi = [], [], []
            r0 = man.cost(kernel, shape, base, "rounds")
            rv = man.cost(kernel, shape, v, "rounds")
            for s in ss:
                e = s["vs_baseline"].get(v) if v != base else None
                if e is None:
                    continue
                d = e.get("dt_ns_unit") or e.get("dt_ns_launch")
                per_uuid.append({"job": s["job"], "uuid": s["uuid"], "ratio": e["ratio"], "delta": s["delta"],
                                 "verdict": e["verdict"], "too_noisy": s["too_noisy"], "dt": d})
                if d and e.get("dt_ns_unit"):
                    dtv.append(d["median"])
                    clk = s["clock"]
                    if rv is not None and r0 is not None and rv != r0 and clk["sm_count"]:
                        if clk["max_sm_mhz"]:
                            cyc_max.append(d["median"] * clk["max_sm_mhz"] * 1e-3 * clk["sm_count"] / (rv - r0))
                        if clk["smi_sm_mhz"]:
                            cyc_smi.append(d["median"] * clk["smi_sm_mhz"] * 1e-3 * clk["sm_count"] / (rv - r0))
            r = rep.get(f"{gm}|{case}|{v}/{base}")
            claim = r["claim"] if r else "none"
            marg = bool(r and r.get("marginal"))
            rows.append({"gpu_model": gm, "kernel": kernel, "shape": shape, "case": case, "variant": v, "role": role,
                         "baseline": base, "is_baseline": v == base, "unit": man.unit_name(kernel),
                         "units_per_launch": ss[0].get("units_per_launch"), "sass_class": man.sass_class(kernel, v),
                         "labels": [lab for _, lab in man.labels(kernel, v)], "correct": correct,
                         "clean_stream": clean["stream"], "clean_control": clean["control"],
                         "count_per_unit": man.cost(kernel, shape, v, "count"), "rounds_per_unit": rv,
                         "per_uuid": per_uuid, "claim": claim, "marginal": marg, "host": host,
                         "delta_fences": fence_n,
                         "dt_ns_unit_median": statistics.median(dtv) if dtv else None,
                         "cycles_per_round_max_clock": statistics.median(cyc_max) if cyc_max else None,
                         "cycles_per_round_smi_clock": statistics.median(cyc_smi) if cyc_smi else None,
                         "resolution": resolution(r, min_uuids(cfg, gm)),
                         "wording": wording(role, correct, man.sass_class(kernel, v), claim, v, base, cfg, marg,
                                            host, fence_n, man.unit_name(kernel),
                                            resolution(r, min_uuids(cfg, gm)) if v != base else None)})
    return rows


def geomeans(stats: list[dict], man: Manifest, cfg: dict, failed: dict, notes: list[str]) -> list[dict]:
    """D12, twice: 'primary' over the geomean_classes, then 'incl. codegen-changed' over every correct
    placement. Each group's geomean is over the kernels whose SASS differs from the baseline; kernels where the
    group's placement IS the baseline (an alias) are counted and listed, never averaged in at 1.0 (M4)."""
    return (_geomeans(stats, man, cfg, failed, notes, cfg["geomean_classes"], "primary")
            + _geomeans(stats, man, cfg, failed, [], None, "incl. codegen-changed"))


def _geomeans(stats: list[dict], man: Manifest, cfg: dict, failed: dict, notes: list[str],
              classes: list[str] | None, label: str) -> list[dict]:
    gshape = cfg.get("geomean_shape") or {}
    headline = set(cfg.get("geomean_headline") or [])
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    same = collections.defaultdict(set)
    missing = set()
    hb = {(s["gpu_model"], s["case"]) for s in stats if s.get("host_bound")}     # MF4: the whole case leaves
    hb_noted = set()
    for s in stats:
        k = s["kernel"]
        if k not in gshape or gshape[k] in (None, "", "PLACEHOLDER"):
            missing.add(k)
            continue
        if s["shape"] != gshape[k] or s.get("delta") is None:
            continue
        if (s["gpu_model"], s["case"]) in hb:
            if (s["gpu_model"], s["case"]) not in hb_noted:
                notes.append(f"geomean: {s['gpu_model']} {s['case']} host-bound, left out (every job)")
                hb_noted.add((s["gpu_model"], s["case"]))
            continue
        if s["too_noisy"] and cfg["geomean_exclude_too_noisy"]:
            notes.append(f"geomean: {s['job']} {s['case']} too noisy, left out")
            continue
        for v, e in s["vs_baseline"].items():
            cls = man.sass_class(k, v)
            if man.role(k, v) != "placement" or f"{k}|{v}" in failed or \
                    (classes is not None and cls is not None and cls not in classes):
                continue
            if not e["ratio"]:
                continue
            for op, lab in man.labels(k, v):
                acc[(s["gpu_model"], op, lab)][k][s["uuid"]].append(e["ratio"]["median"])
        for op, lab in man.labels(k, man.baseline(k)):       # placements whose SASS is the baseline's
            same[(s["gpu_model"], op, lab)].add(k)
    if missing:
        notes.append(f"geomean: no geomean_shape for {', '.join(sorted(missing))}: left out")
    out = []
    for key in sorted(set(acc) | set(same)):
        gm, op, lab = key
        per_k = acc.get(key) or {}
        vals = {k: geomean([geomean(xs) for xs in per_u.values()]) for k, per_u in per_k.items()}
        g = geomean(list(vals.values())) if vals else None
        out.append({"set": label, "group": "headline" if lab in headline else "secondary", "gpu_model": gm,
                    "operation": op, "label": lab, "n_changed": len(vals), "n_identical": len(same.get(key, ())),
                    "n_kernels": len(vals), "geomean_ratio": g, "geomean_speedup": None if g is None else 1 / g,
                    "min_ratio": min(vals.values()) if vals else None,
                    "max_ratio": max(vals.values()) if vals else None, "kernels": vals,
                    "identical_to_baseline": sorted(same.get(key, ())),
                    "uuids": {k: sorted(per_u) for k, per_u in per_k.items()}})
    out.sort(key=lambda g: (g["group"] != "headline", g["gpu_model"], g["label"]))
    return out


def cold_dose(stats: list[dict], man: Manifest, cfg: dict) -> list[dict]:
    """M5: on (kernel, shape)s whose delta controls add fences, cold1/2/4 against the baseline as a
    descriptive dose line: added fence executions per unit, per-UUID median ratio and Δns per unit."""
    out = []
    groups = collections.defaultdict(list)
    for s in stats:
        groups[(s["gpu_model"], s["kernel"], s["shape"])].append(s)
    for (gm, k, shape), ss in sorted(groups.items()):
        n = delta_fences(man, k, shape, cfg)
        if n is None:
            continue
        c0 = man.cost(k, shape, man.baseline(k), "count")
        pts = []
        for c in cfg["delta_controls"]:
            if man.entry(k, c) is None:
                continue
            x = man.cost(k, shape, c, "count")
            per = [{"job": s["job"], "uuid": s["uuid"], "ratio": (s["vs_baseline"].get(c) or {}).get("ratio"),
                    "dt": (s["vs_baseline"].get(c) or {}).get("dt_ns_unit")} for s in ss]
            pts.append({"control": c, "added_count": None if x is None or c0 is None else x - c0, "per_job": per})
        out.append({"gpu_model": gm, "kernel": k, "shape": shape, "unit": man.unit_name(k), "max_added": n,
                    "points": pts})
    return out


# ------------------------------------------------------------------------------------------------- output

def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * (x - 1):+.2f}%"


def ci(s: dict | None) -> str:
    if not s:
        return "—"
    return f"{pct(s['median'])} [{pct(s['lo'])}, {pct(s['hi'])}]"


def num(x, f="{:.3g}") -> str:
    return "—" if x is None else f.format(x)


def short(uuid: str) -> str:
    return (uuid or "?").replace("GPU-", "")[:8]


def markdown(res: dict) -> str:
    cfg = res["config"]
    o = ["# P9 timing", "",
         f"*Generated by `eval/p9_timing.py` from {len(res['jobs'])} job(s). Ratios are time ÷ the kernel's baseline's "
         f"(`{cfg['baseline']}` unless the manifest says otherwise, e.g. `none` for Figure 2) time in the same round (primer and round 0 dropped), medians over rounds with the "
         f"{100 * cfg['ci_level']:.0f} % order-statistic interval, per UUID. δ = max({cfg['delta_floor']}, A/A and "
         f"cold-padding deviations). Claims need D5 replication. Config sha256 `{(res['config_sha256'] or '-')[:12]}`, "
         f"manifest `{(res['manifest_sha256'] or '-')[:12]}`, script `{res['script_sha256'][:12]}`.*", ""]
    if res.get("delta_controls_failed"):
        o += ["**WARNING: a δ control failed its output check and was left out of δ in:** "
              + "; ".join(res["delta_controls_failed"]) + ".", ""]
    dfk = res.get("delta_fence_kernels") or {}
    o += ["**δ contains fences** (a cold-padding control adds fence executions on these kernels, so their nulls are "
          "not 'no difference'): " + ("; ".join(f"`{k}` (≤ {e['max_added']:g} per {e['unit']})" for k, e in dfk.items())
                                      or "none") + ".", ""]
    o += ["## 1. Jobs and GPUs", "", "| job | GPU | product | UUID | cases | SM clock max / smi median (MHz) | "
          "temp max | throttle (non-idle) |", "|---|---|---|---|---|---|---|---|"]
    for j in res["jobs"]:
        c = j["clock"]
        o.append(f"| {j['job']} | {j['gpu_model']} | {j.get('gpu_name') or '?'} | {short(j['uuid'])} | {j['cases']} | "
                 f"{num(c['max_sm_mhz'], '{:.0f}')} / {num(c['sm_median_mhz'], '{:.0f}')} | {num(c['temp_max_c'], '{:.0f}')} | "
                 f"{num(c['throttle_frac'], '{:.0%}')} {' '.join(c['throttle_masks'])} |")
    if res["duplicate_uuids"]:
        o += ["", "**Duplicated UUIDs (jobs sharing a case, counted once, D5):** " + "; ".join(
            f"{short(u)}: {', '.join(js)}" for u, js in res["duplicate_uuids"].items())]
    other = {u: js for u, js in (res.get("same_gpu_jobs") or {}).items() if u not in res["duplicate_uuids"]}
    if other:
        o += ["", "**Same-GPU jobs with disjoint cases (no effect on D5):** " + "; ".join(
            f"{short(u)}: {', '.join(js)}" for u, js in other.items())]
    o += ["", "## 2. Notes and flags", ""]
    o += [f"- {n}" for n in res["notes"]] or ["- none"]
    for s in res["units"]:
        if s["flags"]:
            o.append(f"- {s['job']} {s['case']}: {'; '.join(s['flags'])}")
    o += ["", "## 3. Time table (ratio to shipped; per UUID: median [99 % interval])", "",
          "Placements and the anchor; the controls (aa, cold padding, native) set δ and are in "
          "`p9-k-table.csv` and the JSON. A repeated UUID is marked #2. D5 = replicated sign (+ slower, − faster). "
          "δ † = δ contains fences (cold padding adds fence executions; section 6b).", "",
          "| GPU | kernel | shape | variant | SASS | per UUID | δ | D5 | unit | fences/unit | Δns/unit | "
          "cyc/round (max · smi) | reading |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    unclean = []
    for r in res["k_table"]:
        if r["is_baseline"] or r["role"] in ("dose", "control"):
            continue
        if (r["sass_class"] is not None and r["sass_class"] not in cfg["scoring_classes"]) or not r["correct"]:
            unclean.append(r)
            continue
        o.append(k_row(r))
    o += ["", "## 4. Separate block: codegen changed (SASS class outside scoring_classes, D6) or failed checks (D8): "
          "no speedup claims, not scored", ""]
    if unclean:
        o += ["| GPU | kernel | shape | variant | SASS | per UUID | δ | D5 | unit | fences/unit | Δns/unit | "
              "cyc/round (max · smi) | reading |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        o += [k_row(r) for r in unclean]
    else:
        o.append("none")
    sc = res["scoring"]
    f = cfg.get("f_scoring") or {}
    rv = cfg["r_verdict"]
    o += ["", "## 5. Experiment R: anchor-calibrated verdict (primary), then the ordinal table (descriptive)", ""]
    o += verdict_md(res, "R", cfg)
    o += ["", "### 5.4 Ordinal pair table (descriptive, never a verdict)", ""]
    o += scoring_md(sc["holds"], [p for p in sc["pairs"] if p["experiment"] != "F"], cfg,
                    "concordant / directional at K = 64")
    o += ["", f"## 5F. Experiment F on {f.get('kernel')}: anchor-calibrated verdict (anchor `{f.get('anchor')}`, "
          f"reference `{f.get('reference')}`; own verdicts, never mixed into R)", ""]
    o += verdict_md(res, "F", cfg)
    o += ["", "### 5F.4 Ordinal pair table (descriptive, never a verdict)", ""]
    o += scoring_md(sc.get("f_holds") or {}, [p for p in sc["pairs"] if p["experiment"] == "F"], cfg,
                    f"concordant / directional over {', '.join(f.get('shapes') or [])}")
    o += ["", "## 6. Dose series", ""]
    if res["dose"]:
        rho = cfg["dose"]["rho"]
        bands = "; ".join(f"{k} if ⊂ [{a:g}, {b:g}]" for k, (a, b) in rho["bands"].items())
        o += [f"**ρ_dose = [Δt({rho['numerator'][0]}) − Δt({rho['numerator'][1]})] ÷ [Δt({rho['denominator'][0]}) − "
              f"Δt({rho['denominator'][1]})]**, per round, median [99 %] over rounds. Verdict bands: {bands}; else "
              "neither. It needs the band replicated (D5) at every dose shape.", ""]
        for gm, v in (res.get("dose_verdict") or {}).items():
            o.append(f"- **{gm}: {v['verdict']}** ({v['reason']}).")
        rs = (cfg["dose"].get("rho_side") or {})
        o += ["", f"| job | UUID | shape | ρ_dose | band | side (descriptive): [Δt({'−'.join(rs.get('numerator') or [])})] ÷ "
              f"[Δt({'−'.join(rs.get('denominator') or [])})] |", "|---|---|---|---|---|---|"]
        for d in res["dose"]:
            r, sd = (d.get("rho") or {}).get("rho") or {}, (d.get("rho") or {}).get("rho_side") or {}

            def rc(x):
                q = x.get("rho")
                return "—" if not q else f"{q['median']:.3g} [{q['lo']:.3g}, {q['hi']:.3g}]" + (
                    "" if x.get("defined") else " (undefined: denominator not > 0)")
            band = "noisy" if d["too_noisy"] else (r.get("band") or "—")
            o.append(f"| {d['job']} | {short(d['uuid'])} | {d['shape']} | {rc(r)} | {band} | {rc(sd)} |")
        o.append("")
        fits = ["a|rounds", "b|rounds", "c|rounds", "a|count", "b|count", "c|count", "combined|rounds",
                "combined|count"]
        o += ["Slopes of Δt (vs shipped) against the added fence rounds or warp-executions per unit, fitted through "
              "the origin per round (combined: both regressors over all arms); median [99 %] over rounds, in cycles "
              "per SM and unit (slope × max SM clock × SMs). ns slopes and the smi-clock values are in the JSON.",
              "", "Dose variants left out of the fits (SASS class outside scoring_classes): " + (", ".join(
                  sorted({v for d in res["dose"] for v in d["left_out_of_fits"]})) or "none") + ".", "",
              "| job | UUID | shape | " + " | ".join(f.replace("|", " vs ") for f in fits) + " |", "|---|---|---|" + "---|" * len(fits)]
        for d in res["dose"]:
            cells = []
            for k in fits:
                c = (d["slopes"].get(k) or {}).get("cycles_max_clock")
                cells.append("—" if not c else f"{c['median']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]")
            o.append(f"| {d['job']} | {short(d['uuid'])} | {d['shape']} | " + " | ".join(cells) + " |")
        comps = list(dict.fromkeys(c["name"] for d in res["dose"] for c in d["comparisons"]))
        pairs = {c["name"]: "/".join(c["pair"]) for d in res["dose"] for c in d["comparisons"]}
        o += ["", "Comparisons (time ratio i/j, median [99 %]; descriptive):", ""]
        o += ["| job | shape | " + " | ".join(f"{n} ({pairs[n]})" for n in comps) + " |",
              "|---|---|" + "---|" * len(comps)] if comps else ["none"]
        for d in res["dose"] if comps else []:
            by = {c["name"]: c for c in d["comparisons"]}
            o.append(f"| {d['job']} | {d['shape']} | " + " | ".join(ci((by.get(n) or {}).get("ratio")) for n in comps)
                     + " |")
        o += ["", "Predicted vs measured Δt per unit (ns): median over UUIDs of the per-job medians; count via arm "
              f"{cfg['dose']['predict'].get('count')} slope, rounds via arm {cfg['dose']['predict'].get('rounds')} "
              "slope, combined = both regressors; k/n = jobs whose measured − predicted interval contains 0.", "",
              "| GPU | shape | variant | Δcount | Δrounds | measured | count | rounds | combined |",
              "|---|---|---|---|---|---|---|---|---|"]
        pooled = collections.defaultdict(list)
        for d in res["dose"]:
            for v, e in d["predictions"].items():
                pooled[(d["gpu_model"], d["shape"], v)].append(e)
        for (gm, shape, v), es in pooled.items():
            def med(key):
                xs = [e[key]["median"] for e in es if e.get(key)]
                return statistics.median(xs) if xs else None

            def pc(name):
                m = med(f"pred_{name}")
                ok = sum(bool(e.get(f"agrees_{name}")) for e in es)
                return "—" if m is None else f"{m:.4g} ({ok}/{len(es)})"
            o.append(f"| {gm} | {shape} | {v} | {es[0]['d_count']:g} | {es[0]['d_rounds']:g} | "
                     f"{num(med('measured'), '{:.4g}')} | {pc('count')} | {pc('rounds')} | {pc('combined')} |")
    else:
        o.append("no dose data")
    o += ["", "### 6b. Cold padding as a dose line (descriptive; kernels whose δ contains fences)", ""]
    if res.get("cold_dose"):
        o += ["| GPU | kernel | shape | control | added fences per unit | per UUID: ratio to baseline | Δns/unit |",
              "|---|---|---|---|---|---|---|"]
        for c in res["cold_dose"]:
            for pt in c["points"]:
                per = "; ".join(f"{short(x['uuid'])} {ci(x['ratio'])}" for x in pt["per_job"])
                dt_ = [x["dt"]["median"] for x in pt["per_job"] if x.get("dt")]
                o.append(f"| {c['gpu_model']} | {c['kernel']} | {c['shape']} | {pt['control']} | "
                         f"{num(pt['added_count'], '{:g}')} per {c['unit']} | {per} | "
                         f"{num(statistics.median(dt_) if dt_ else None, '{:.3g}')} |")
    else:
        o.append("none")
    o += ["", "## 7. Geomeans (D12: one shape per kernel; ratio to the baseline; min–max over kernels)", ""]
    if res["geomeans"]:
        o += [f"Headline groups per GPU model: {', '.join(cfg.get('geomean_headline') or [])}; all others are "
              f"secondary. Each geomean is over the kernels whose SASS differs from the baseline (n changed); "
              f"kernels where the placement is the baseline (n identical) are listed, not averaged in. Primary: "
              f"placements of SASS class {', '.join(cfg['geomean_classes'])}; beside it, every correct placement "
              "('incl. codegen-changed'). Too-noisy and host-bound cases are left out.", "",
              "| group | GPU | operation | placement | primary: n changed / n identical | primary: geomean "
              "ratio (min–max) | incl. codegen-changed: n changed / n identical | incl. codegen-changed: geomean "
              "ratio (min–max) | identical to baseline |", "|---|---|---|---|---|---|---|---|---|"]
        by = collections.defaultdict(dict)
        for g in res["geomeans"]:
            by[(g["group"], g["gpu_model"], g["operation"], g["label"])][g["set"]] = g
        for (grp, gm, op, lab), sets in sorted(by.items(), key=lambda x: (x[0][0] != "headline", x[0][1:])):
            cells = []
            for name in ("primary", "incl. codegen-changed"):
                g = sets.get(name)
                if not g:
                    cells += ["—", "—"]
                    continue
                cells.append(f"{g['n_changed']} / {g['n_identical']}")
                cells.append("—" if g["geomean_ratio"] is None else
                             f"{pct(g['geomean_ratio'])} ({pct(g['min_ratio'])} – {pct(g['max_ratio'])})")
            ident = sorted({k for g in sets.values() for k in g["identical_to_baseline"]})
            name = f"**{grp}**" if grp == "headline" else grp
            o.append(f"| {name} | {gm} | {op} | {lab} | " + " | ".join(cells) + f" | {', '.join(ident) or '—'} |")
    else:
        o.append("none (no geomean_shape configured?)")
    o += ["", "## 8. A/A by position, host time (per job; per case in the JSON)", "",
          "| job | cases | max abs(A/A before − A/A after shipped) | max abs(position effect) | host-bound cases |",
          "|---|---|---|---|---|"]
    for j in res["jobs"]:
        us = [s for s in res["units"] if s["job"] == j["job"]]
        diffs, pes, hb = [], [], []
        for s in us:
            aa = s.get("aa_position") or {}
            b, a = aa.get("aa_before_baseline"), aa.get("aa_after_baseline")
            if b and a:
                diffs.append(abs(b["median"] - a["median"]))
            pes += [abs(x - 1) for x in (s.get("position_effect") or {}).values()]
            if s.get("host_bound"):
                h = s["host"]
                hb.append(f"{s['case']} ({h['host_bound_batches']}/{h['batches']}, median {h['median_enqueue_frac']:.2f})")
        o.append(f"| {j['job']} | {len(us)} | {num(max(diffs, default=None), '{:.3%}')} | "
                 f"{num(max(pes, default=None), '{:.3%}')} | {'; '.join(hb) or 'none'} |")
    return "\n".join(o) + "\n"


def scoring_md(holds: dict, pairs: list[dict], cfg: dict, conc_label: str) -> list[str]:
    if not pairs:
        return ["no scored pairs"]
    o = []
    if holds:
        o += [f"| GPU | kernel | model | verdict | discordant | {conc_label} | classes |",
              "|---|---|---|---|---|---|---|"]
        for h in holds.values():
            m = h["model"] + (" (sensitivity)" if h["sensitivity"] else "")
            cls = ", ".join(f"{k} {v}" for k, v in sorted(h["classes"].items()))
            o.append(f"| {h['gpu_model']} | {h['kernel']} | {m} | **{h['verdict']}** | {h['discordant']} | "
                     f"{h['concordant_k64']} / {h['directional_k64']} | {cls} |")
        o.append("")
    o += ["Classes: concordant / discordant / unresolved / tie-consistent / tie-inconsistent (a unit resolves a "
          "predicted tie) / **tie violated** (a predicted tie with a D5 claim). **null vs predicted effect**: a "
          "directional pair inside ±δ on ≥ 2 UUIDs while the calibrated model predicts |ρ_m − 1| ≥ "
          f"{cfg['r_verdict']['null_effect_factor']:g}δ there. D5 'm' = marginal (may be layout).", "",
          "| GPU | kernel | shape | pair (i/j) | per UUID | D5 | " + " | ".join(cfg["models"]) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(cfg["models"])]
    for p in pairs:
        per = " ".join(f"{short(u)}:{v}" for u, v in sorted(p["per_uuid"].items()))
        cells = []
        for m in cfg["models"]:
            x = p["models"][m]
            cl = f"**{x['class']}**" if x["class"] == "tie violated" else x["class"]
            cells.append(f"{num(x['cost_i'], '{:g}')}/{num(x['cost_j'], '{:g}')} {x['predicted'] or '—'} → {cl}"
                         + ("; **null vs predicted effect**" if x.get("null_vs_effect") else ""))
        d5 = p["claim"] + ("m" if p.get("marginal") else "")
        o.append(f"| {p['gpu_model']} | {p['kernel']} | {p['shape']} | {p['pair']} | {per} | {d5} | "
                 + " | ".join(cells) + " |")
    return o


def verdict_md(res: dict, exp: str, cfg: dict) -> list[str]:
    """The anchor-calibrated verdict of experiment R or F: per model (main classes and the clean-only
    sensitivity set side by side), then the per-shape, per-placement table."""
    rv = cfg["r_verdict"]
    main = [v for v in res["verdicts"]["main"] if v["experiment"] == exp]
    sens = {(v["gpu_model"], v["kernel"]): v for v in res["verdicts"]["sensitivity_classes"] if v["experiment"] == exp}
    if not main:
        return ["no data"]
    frame = main[0]["frame"]
    rule = ("ρ_m(i) = 1 + f·(c_i/c_ref − 1), f = 1 − median(t_anchor/t_ref), measured = t_i/t_ref" if frame == "reference"
            else "ρ_m(i) = 1 + f·c_i/c_ref, f = median(t_ref/t_anchor) − 1, measured = t_i/t_anchor")
    o = [f"{rule}; f's interval is first widened by ±δ of that job (the anchor is a cubin with its own layout "
         f"effect), then carried into ρ's by its endpoints (the f column shows the raw interval). An inconsistency "
         f"that disappears with the measured interval widened by ±{cfg['marginal_factor']:g}δ is marginal; a model "
         f"failing only through those 'fails, marginal (may be layout)'. i is consistent on a UUID when its measured "
         f"interval ±δ meets ρ_m(i)'s interval (every job of the UUID). m holds when every scored placement is "
         f"consistent on ≥ {rv['min_uuids']} UUIDs at ≥ {rv['min_shapes']} verdict shapes and inconsistent on "
         f"≥ {rv['min_uuids']} UUIDs at none. A shape is uninformative unless the anchor is D5-resolved faster than "
         f"the reference; ≥ {rv['uninformative_shapes']} uninformative shapes make the kernel uninformative. "
         f"Main models: {', '.join(rv['models'])} (more than one holding = not discriminated); others are "
         "sensitivity.", "",
         f"| GPU | kernel | model | verdict (classes {', '.join(cfg['scoring_classes'])}) | placements ok / scored | "
         f"verdict (sensitivity: classes {', '.join(cfg['sensitivity_scoring_classes'])}) | uninformative shapes |",
         "|---|---|---|---|---|---|---|"]
    for v in main:
        sv = sens.get((v["gpu_model"], v["kernel"]))
        for m, x in v["models"].items():
            ok = sum(p["ok"] for p in x["placements"].values())
            sm = (sv or {}).get("models", {}).get(m, {}).get("verdict", "—")
            o.append(f"| {v['gpu_model']} | {v['kernel']} | {m}{' (sensitivity)' if x['sensitivity'] else ''} | "
                     f"**{x['verdict']}** | {ok} / {len(x['placements'])} | {sm} | "
                     f"{', '.join(x['uninformative_shapes']) or 'none'} |")
        o.append(f"| {v['gpu_model']} | {v['kernel']} | **summary** | **{v['summary']}** | | "
                 f"{(sv or {}).get('summary', '—')} | |")
    o += ["", "Per shape and placement (ρ_m and measured: median [99 %] per UUID; C = consistent, I = inconsistent, "
          "M = jobs of the UUID disagree; descriptive shapes carry no verdict):", "",
          "| GPU | kernel | shape | anchor D5 | f per UUID | placement | SASS | model | per UUID: ρ_m · measured → C/I |",
          "|---|---|---|---|---|---|---|---|---|"]
    tag = {"consistent": "C", "inconsistent": "I", "marginally inconsistent": "I (marginal)", "mixed": "M",
           "noisy": "noisy", "n/a": "n/a"}
    for v in main:
        for shape, sr in v["shapes"].items():
            kind = "" if sr["verdict_shape"] else " (descriptive)"
            fcell = "; ".join(f"{short(x['uuid'])} {ci2(x['f'])}" for x in sr["f"].values())
            anc = sr["anchor_claim"] + ("" if sr["informative"] else " (uninformative)")
            for pl, row in sr["placements"].items():
                for m, mm in row["models"].items():
                    cells = []
                    for jk, x in row["per_job"].items():
                        e = x["models"][m]
                        if e["rho"] is None:
                            cells.append(f"{short(x['uuid'])} no prediction")
                            continue
                        cells.append(f"{short(x['uuid'])} {ci(e['rho'])} · {ci(x['measured'])} → "
                                     f"{tag.get(e['verdict'], e['verdict'])}")
                    o.append(f"| {v['gpu_model']} | {v['kernel']} | {shape}{kind} | {anc} | {fcell} | {pl} | "
                             f"{row['sass_class'] or '—'} | {m} | {'; '.join(cells)} |")
    return o


def ci2(s: dict | None) -> str:
    """A fraction (not a ratio) as % with its interval."""
    if not s:
        return "—"
    return f"{100 * s['median']:.2f}% [{100 * s['lo']:.2f}, {100 * s['hi']:.2f}]"


def k_row(r: dict) -> str:
    seen = collections.Counter()
    cells = []
    for p in r["per_uuid"]:
        seen[p["uuid"]] += 1
        tag = f"#{seen[p['uuid']]}" if seen[p["uuid"]] > 1 else ""
        cells.append(f"{short(p['uuid'])}{tag} {ci(p['ratio'])}{' (noisy)' if p['too_noisy'] else ''}")
    per = "; ".join(cells)
    deltas = "/".join(f"{100 * p['delta']:.2f}" for p in r["per_uuid"] if p["delta"] is not None) + \
        (" †" if r.get("delta_fences") else "")
    cyc = f"{num(r['cycles_per_round_max_clock'], '{:.1f}')} · {num(r['cycles_per_round_smi_clock'], '{:.1f}')}"
    return (f"| {r['gpu_model']} | {r['kernel']} | {r['shape']} | {r['variant']} | {r['sass_class'] or '—'} | {per} | {deltas} % | {r['claim']} | "
            f"{r['unit'] if r['units_per_launch'] else 'launch'} | {num(r['count_per_unit'], '{:g}')} | {num(r['dt_ns_unit_median'], '{:.3g}')} | {cyc} | {r['wording']} |")


def write_csvs(res: dict, man: Manifest, cfg: dict, plots_dir: pathlib.Path) -> list[pathlib.Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    gshape = cfg.get("geomean_shape") or {}
    first_shape = {}
    for r in res["k_table"]:
        first_shape.setdefault((r["gpu_model"], r["kernel"]), r["shape"])
    b_rows = []
    for r in res["k_table"]:
        want = gshape.get(r["kernel"])
        if want in (None, "", "PLACEHOLDER"):
            want = first_shape[(r["gpu_model"], r["kernel"])]
        if r["shape"] != want or r["role"] != "placement" or r["is_baseline"]:
            continue
        if not r["correct"] or (r["sass_class"] is not None and r["sass_class"] not in cfg["scoring_classes"]):
            continue
        ops = man.labels(r["kernel"], r["variant"]) or [(None, r["variant"])]
        for p in r["per_uuid"]:
            if not p["ratio"]:
                continue
            q = p["ratio"]
            b_rows.append({"gpu_model": r["gpu_model"], "kernel": r["kernel"], "shape": r["shape"],
                           "variant": r["variant"], "baseline": r["baseline"], "sass_class": r["sass_class"],
                           "operation": ops[0][0] or "", "label": ops[0][1],
                           "uuid": p["uuid"], "job": p["job"], "ratio": q["median"], "ratio_lo": q["lo"],
                           "ratio_hi": q["hi"], "speedup": 1 / q["median"], "speedup_lo": 1 / q["hi"],
                           "speedup_hi": 1 / q["lo"], "delta": p["delta"], "verdict": p["verdict"],
                           "claim": r["claim"], "marginal": r["marginal"], "host": r["host"] or "",
                           "wording": r["wording"]})
    pc = cfg.get("plot_c") or {}
    c_rows = []
    for d in res["dose"]:
        if d["gpu_model"] != pc.get("gpu") or d["shape"] != pc.get("shape"):
            continue
        for v, e in d["doses"].items():
            if e["dt"]:
                c_rows.append(_c_row(d, v, "dose", e["arm"], man, cfg, e["dt"]))
        for v, e in d["predictions"].items():
            if e["measured"]:
                kind = "anchor" if man.role(cfg["dose"]["kernel"], v) == "anchor" else "placement"
                c_rows.append(_c_row(d, v, kind, "", man, cfg, e["measured"]))
        c_rows.append(_c_row(d, man.baseline(cfg["dose"]["kernel"]), "placement", "", man, cfg,
                             {"median": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}))
    paths = []
    for name, rows in (("p9-plot-b.csv", b_rows), ("p9-plot-c.csv", c_rows)):
        p = plots_dir / name
        with p.open("w", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        paths.append(p)
    p = plots_dir / "p9-k-table.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gpu_model", "kernel", "shape", "variant", "baseline", "role", "correct", "sass_class", "unit",
                    "units_per_launch", "uuid", "job",
                    "ratio", "ratio_lo", "ratio_hi", "delta", "delta_fences", "verdict", "claim", "marginal", "host",
                    "count_per_unit", "dt_ns_unit", "wording"])
        for r in res["k_table"]:
            for q in r["per_uuid"]:
                s = q["ratio"] or {}
                w.writerow([r["gpu_model"], r["kernel"], r["shape"], r["variant"], r["baseline"], r["role"],
                            r["correct"], r["sass_class"], r["unit"], r["units_per_launch"], q["uuid"], q["job"],
                            s.get("median"), s.get("lo"), s.get("hi"), q["delta"], r["delta_fences"], q["verdict"],
                            r["claim"], r["marginal"], r["host"], r["count_per_unit"],
                            (q["dt"] or {}).get("median"), r["wording"]])
    paths.append(p)
    return paths


def _c_row(d: dict, v: str, kind: str, arm: str, man: Manifest, cfg: dict, s: dict) -> dict:
    k = cfg["dose"]["kernel"]
    return {"gpu_model": d["gpu_model"], "uuid": d["uuid"], "job": d["job"], "kernel": k, "shape": d["shape"],
            "variant": v, "kind": kind, "arm": arm, "count_per_unit": man.cost(k, d["shape"], v, "count"),
            "rounds_per_unit": man.cost(k, d["shape"], v, "rounds"), "dt": s["median"], "dt_lo": s["lo"],
            "dt_hi": s["hi"], "unit": d["unit"]}


# ------------------------------------------------------------------------------------------ predictions

def predicted_variants(man: Manifest, kernel: str, cfg: dict) -> list[str]:
    """Experiment R's scored variants: placements of a scoring class plus the anchor, baseline first."""
    k = man.kernels.get(kernel) or {}
    base = man.baseline(kernel)
    out = []
    for v in k.get("variants", []):
        role = v.get("role") or infer_role(v["name"])
        if role == "anchor" or (role == "placement" and man.sass_class(kernel, v["name"]) in cfg["scoring_classes"]):
            out.append(v["name"])
    return sorted(out, key=lambda n: n != base)


def predictions(man: Manifest, cfg: dict) -> dict:
    """Pre-registered predictions from the manifest and config only (no timing data)."""
    models = list(cfg["models"]) + list(cfg.get("sensitivity_models") or [])
    tb = cfg["tie_band"]
    rank_out = []
    rv = cfg["r_verdict"]
    qmodels = list(dict.fromkeys(list(rv["models"]) + list(cfg.get("sensitivity_models") or [])))
    for spec in calib_specs(cfg, man):
        exp, kernel = spec["experiment"], spec["kernel"]
        if kernel not in man.kernels:
            rank_out.append({"experiment": exp, "kernel": kernel, "missing": True})
            continue
        base = man.baseline(kernel)
        vs = predicted_variants(man, kernel, cfg)
        left_out = [v["name"] for v in man.kernels[kernel]["variants"]
                    if (v.get("role") or infer_role(v["name"])) == "placement" and v["name"] not in vs]
        prior = rv.get("prior_f") if exp == "R" else (cfg.get("f_scoring") or {}).get("prior_f")
        for shape in spec["shapes"] + [x for x in spec["descriptive_shapes"] if x not in spec["shapes"]]:
            costs = {m: {v: man.cost(kernel, shape, v, m) for v in vs} for m in models}
            null = {m: [v for v, c in costs[m].items() if c is None] for m in models}
            pairs = []
            for a in range(len(vs)):
                for b in range(a + 1, len(vs)):
                    i, j = (vs[b], vs[a]) if vs[a] == base else (vs[a], vs[b])
                    row = {"pair": f"{i}/{j}", "i": i, "j": j, "models": {}}
                    for m in models:
                        ci, cj = costs[m][i], costs[m][j]
                        ratio = None if ci is None or cj is None or cj == 0 else ci / cj
                        row["models"][m] = {"cost_i": ci, "cost_j": cj, "ratio": ratio,
                                            "predicted": predict(ci, cj, tb) or "no prediction"}
                    main = {row["models"][m]["predicted"] for m in cfg["models"]} - {"no prediction"}
                    row["discriminating"] = len(main) > 1     # among the main models that predict
                    pairs.append(row)
            orders = {m: [v for v, _ in sorted(((v, c) for v, c in costs[m].items() if c is not None),
                                                key=lambda x: (x[1], x[0]))] for m in models}
            pf = prior if shape in spec["shapes"] else None      # the prior f is a K = 64 number
            cal = {}
            for m in qmodels:
                c_ref = man.cost(kernel, shape, spec["reference"], m)
                cal[m] = {}
                for v in vs:
                    if v in (spec["anchor"], spec["reference"]) or man.role(kernel, v) != "placement":
                        continue
                    k = rho_coef(man.cost(kernel, shape, v, m), c_ref, spec["frame"])
                    cal[m][v] = {"k": k, "rho_at_prior_f": None if k is None or pf is None else 1 + pf * k}
            rank_out.append({"experiment": exp, "kernel": kernel, "shape": shape,
                             "role": "verdict" if shape in spec["shapes"] else "descriptive",
                             "baseline": base, "variants": vs, "anchor": spec["anchor"],
                             "reference": spec["reference"], "frame": spec["frame"], "prior_f": pf,
                             "calibrated": cal, "left_out_placements": left_out,
                             "aliases": {v: (man.entry(kernel, v) or {}).get("aliases") or [] for v in vs},
                             "sass_class": {v: man.sass_class(kernel, v) for v in vs}, "costs": costs,
                             "no_prediction": null, "order_cheapest_first": orders, "pairs": pairs})
    dcfg = cfg["dose"]
    dose_out = []
    k = dcfg["kernel"]
    if k in man.kernels:
        base = man.baseline(k)
        for shape in dcfg["shapes"]:
            for comp in dcfg.get("comparisons", []):
                i, j = comp["pair"]
                row = {"shape": shape, "name": comp["name"], "pair": [i, j], "tests": comp.get("tests"), "models": {}}
                for m in models:
                    c0, ci, cj = (man.cost(k, shape, x, m) for x in (base, i, j))
                    di = None if None in (c0, ci) else ci - c0
                    dj = None if None in (c0, cj) else cj - c0
                    row["models"][m] = {"d_i": di, "d_j": dj,
                                        "dt_ratio": None if di is None or not dj else di / dj}
                dose_out.append(row)
    rho_out = []
    rho = dcfg.get("rho") or {}
    if k in man.kernels and rho:
        for shape in dcfg["shapes"]:
            row = {"shape": shape, "numerator": rho["numerator"], "denominator": rho["denominator"], "models": {}}
            for m in models:
                c = {x: man.cost(k, shape, x, m) for x in rho["numerator"] + rho["denominator"]}
                if None in c.values() or c[rho["denominator"][0]] == c[rho["denominator"][1]]:
                    row["models"][m] = {"rho": None, "band": None}
                    continue
                r = (c[rho["numerator"][0]] - c[rho["numerator"][1]]) / (c[rho["denominator"][0]] - c[rho["denominator"][1]])
                band = next((b for b, (lo, hi) in rho["bands"].items() if lo <= r <= hi), "neither")
                row["models"][m] = {"rho": r, "band": band,
                                    "num": c[rho["numerator"][0]] - c[rho["numerator"][1]],
                                    "den": c[rho["denominator"][0]] - c[rho["denominator"][1]]}
            rho_out.append(row)
    return {"schema": "p9-predictions/2", "tie_band": tb, "models": cfg["models"],
            "sensitivity_models": cfg.get("sensitivity_models") or [], "scoring_classes": cfg["scoring_classes"],
            "r_verdict": rv, "rank": rank_out, "dose": dose_out, "dose_rho": rho_out,
            "dose_bands": rho.get("bands")}


def predictions_md(pr: dict) -> str:
    models = pr["models"] + pr["sensitivity_models"]
    mname = {m: m + (" (sens.)" if m in pr["sensitivity_models"] else "") for m in models}
    sym = {"+": "i slower", "-": "i faster", "tie": "tie", "no prediction": "no prediction"}
    rv = pr["r_verdict"]
    o = ["# P9 pre-registered predictions (experiments R and F, and the dose series)", "",
         f"*Generated by `eval/p9_timing.py --predictions` from the variant manifest and the analysis config. "
         f"Model costs per unit (manifest `models[shape]`). **Primary (verdict) predictions are the "
         f"anchor-calibrated ρ_m(i) = 1 + f·k_m(i)** for the main models ({', '.join(rv['models'])}): R measures "
         f"t_i/t_reference with k = c_i/c_reference − 1 and f = 1 − median(t_anchor/t_reference); F measures "
         f"t_i/t_anchor with k = c_i/c_reference and f = median(t_reference/t_anchor) − 1. f comes from the data; "
         f"ρ at R's prior f = {rv.get('prior_f')} is illustrative only. The ordinal pair table is descriptive: a "
         f"pair i/j is directional when the costs differ by ≥ {pr['tie_band']}× (a zero against a non-zero is "
         f"directional), else a predicted tie; a null cost gives no prediction. Scored: placements of SASS class "
         f"{', '.join(pr['scoring_classes'])} plus the anchor. Discriminating = the main ordinal models "
         f"({', '.join(pr['models'])}) disagree. Rules: `results/p9-analysis-rules.md`.*", ""]
    for r in pr["rank"]:
        if r.get("missing"):
            o += [f"## {r['experiment']}: {r['kernel']}: not in the manifest", ""]
            continue
        o += [f"## {r['experiment']}: {r['kernel']} {r['shape']} (baseline `{r['baseline']}`; "
              f"{'verdict shape' if r['role'] == 'verdict' else 'descriptive shape, no verdict'})", ""]
        pf = r["prior_f"]
        o += [f"Calibrated (anchor `{r['anchor']}`, reference `{r['reference']}`, measured against the "
              f"{r['frame']}): k_m(i), and ρ_m(i) − 1 at f = {pf if pf is not None else '— (no prior)'}.", "",
              "| model | " + " | ".join(r["calibrated"][next(iter(r["calibrated"]))]) + " |",
              "|---|" + "---|" * len(r["calibrated"][next(iter(r["calibrated"]))])]
        for m, row in r["calibrated"].items():
            cells = []
            for v, x in row.items():
                if x["k"] is None:
                    cells.append("no prediction")
                else:
                    cells.append(f"k {x['k']:+.4g}" + ("" if x["rho_at_prior_f"] is None
                                                       else f", {100 * (x['rho_at_prior_f'] - 1):+.2f}%"))
            o.append(f"| {mname.get(m, m)} | " + " | ".join(cells) + " |")
        o.append("")
        al = "; ".join(f"`{v}` = {', '.join(a)}" for v, a in r["aliases"].items() if a)
        o.append(f"Scored: {', '.join(f'`{v}` ({r['sass_class'][v]})' for v in r['variants'])}."
                 + (f" Aliases (identical SASS): {al}." if al else "")
                 + (f" Left out (SASS class): {', '.join(r['left_out_placements'])}." if r["left_out_placements"] else ""))
        o += ["", "| model | " + " | ".join(r["variants"]) + " | order (cheapest first) |",
              "|---|" + "---|" * len(r["variants"]) + "---|"]
        for m in models:
            cells = ["no prediction" if r["costs"][m][v] is None else f"{r['costs'][m][v]:g}" for v in r["variants"]]
            order = " < ".join(r["order_cheapest_first"][m]) or "no prediction"
            o.append(f"| {mname[m]} | " + " | ".join(cells) + f" | {order} |")
        o += ["", "| pair i/j | " + " | ".join(f"{mname[m]}: ratio → prediction" for m in models)
              + " | discriminating |", "|---|" + "---|" * len(models) + "---|"]
        for p in r["pairs"]:
            cells = []
            for m in models:
                x = p["models"][m]
                rt = "—" if x["ratio"] is None else f"{x['ratio']:.3g}"
                if x["cost_j"] == 0 and x["cost_i"] not in (None, 0):
                    rt = "∞"
                cells.append(f"{rt} → {sym[x['predicted']]}")
            o.append(f"| {p['pair']} | " + " | ".join(cells) + f" | {'**yes**' if p['discriminating'] else 'no'} |")
        nulls = "; ".join(f"{mname[m]}: {', '.join(r['no_prediction'][m])}" for m in models if r["no_prediction"][m])
        if nulls:
            o += ["", f"No prediction (null model value): {nulls}."]
        disc = [p["pair"] for p in r["pairs"] if p["discriminating"]]
        o += ["", f"Discriminating pairs: {', '.join(disc) or 'none'}.", ""]
    if pr["dose"]:
        o += ["## Dose series: predicted ratio of Δt (vs baseline), i over j", "",
              "Δ = model value of the variant minus the baseline's, per unit. count predicts 1 for the count-matched "
              "pairs; rounds predicts the ratio of added fence rounds.", "",
              "| shape | comparison | pair i/j | " + " | ".join(f"{mname[m]}: Δi/Δj = ratio" for m in models) + " |",
              "|---|---|---|" + "---|" * len(models)]
        for d in pr["dose"]:
            cells = []
            for m in models:
                x = d["models"][m]
                cells.append("no prediction" if x["dt_ratio"] is None
                             else f"{x['d_i']:g}/{x['d_j']:g} = {x['dt_ratio']:.3g}")
            o.append(f"| {d['shape']} | {d['name']} | {'/'.join(d['pair'])} | " + " | ".join(cells) + " |")
    if pr.get("dose_rho"):
        b = pr["dose_bands"]
        r0 = pr["dose_rho"][0]
        o += ["", f"## Dose verdict: ρ_dose = [Δt({r0['numerator'][0]}) − Δt({r0['numerator'][1]})] ÷ "
              f"[Δt({r0['denominator'][0]}) − Δt({r0['denominator'][1]})]", "",
              "Bands: " + "; ".join(f"{k} ⊂ [{lo:g}, {hi:g}]" for k, (lo, hi) in b.items())
              + "; else neither. Needs the band replicated (D5) at every dose shape.", "",
              "| shape | " + " | ".join(mname[m] for m in models) + " |", "|---|" + "---|" * len(models)]
        for d in pr["dose_rho"]:
            cells = ["no prediction" if x["rho"] is None else f"{x['num']:g}/{x['den']:g} = {x['rho']:.3g} → {x['band']}"
                     for x in (d["models"][m] for m in models)]
            o.append(f"| {d['shape']} | " + " | ".join(cells) + " |")
    return "\n".join(o) + "\n"


# -------------------------------------------------------------------------------------------------- main

def analyze(raw_dirs: list[pathlib.Path], manifest_path: pathlib.Path | None, config_path: pathlib.Path | None) -> dict:
    cfg = load_config(config_path)
    man_data = json.loads(manifest_path.read_text()) if manifest_path and manifest_path.exists() else None
    man = Manifest(man_data, cfg["baseline"])
    notes: list[str] = []
    if man_data is None:
        notes.append("no manifest: roles inferred from names, no model scoring, no clean-SASS flags")
    jobs = [load_job(p) for p in raw_dirs]
    jobclock = {j.name: job_clock(j) for j in jobs}
    units, failed = build_units(jobs, man, notes)
    for u in units:
        if man_data is not None and u.kernel not in man.kernels:
            notes.append(f"{u.job.name} {u.case}: kernel {u.kernel} not in the manifest")
    stats = {u.key: unit_stats(u, man, cfg, jobclock) for u in units}
    for u in units:
        if len(u.rounds) < cfg["min_rounds"]:
            notes.append(f"{u.job.name} {u.case}: {len(u.rounds)} counted rounds < min_rounds {cfg['min_rounds']}")
        for v in u.variants:
            if man_data is not None and man.entry(u.kernel, v) is None and man.role(u.kernel, v) != "control":
                notes.append(f"{u.job.name} {u.case}: variant {v} not in the manifest")
    stat_list = list(stats.values())
    rep = replicate(stat_list, cfg)
    scored = {}
    for u in units:
        scored.setdefault((u.model, u.case), set()).update(scoring_set(u, man, cfg))
    by_uuid = collections.defaultdict(set)
    for j in jobs:
        by_uuid[j.uuid].add(j.name)
    jcases = {j.name: {u.case for u in units if u.job is j} for j in jobs}

    def share_case(js):
        seen = collections.Counter(c for jn in js for c in jcases[jn])
        return any(n > 1 for n in seen.values())
    same_gpu = {u: sorted(js) for u, js in by_uuid.items() if len(js) > 1}
    dups = {u: js for u, js in same_gpu.items() if share_case(js)}       # counted once only where cases meet
    for u, js in dups.items():
        notes.append(f"D5: UUID {u} ran {len(js)} jobs ({', '.join(js)}): counted once ({cfg['duplicate_uuid_rule']})")
    res = {
        "schema": "p9-timing/1", "config": cfg,
        "config_sha256": sha256(config_path), "manifest_sha256": sha256(manifest_path),
        "script_sha256": sha256(pathlib.Path(__file__)),
        "jobs": [{"job": j.name, "path": str(j.path), "uuid": j.uuid, "gpu_model": j.model, "gpu_name": j.env["name"],
                  "start_utc": j.env["start_utc"], "end_utc": j.env["end_utc"],
                  "cases": len({u.case for u in units if u.job is j}), "clock": jobclock[j.name]} for j in jobs],
        "uuids": {m: sorted({j.uuid for j in jobs if j.model == m}) for m in sorted({j.model for j in jobs})},
        "duplicate_uuids": dups, "same_gpu_jobs": same_gpu, "failed_checks": failed, "notes": notes, "units": stat_list,
        "replication": rep,
    }
    calib = calibrate(units, stats, man, cfg)
    res["calibration"] = calib
    res["verdicts"] = {"main": calibrated_verdicts(calib, man, cfg, cfg["scoring_classes"]),
                       "sensitivity_classes": calibrated_verdicts(calib, man, cfg,
                                                                  cfg["sensitivity_scoring_classes"])}
    res["scoring"] = score_models(rep, man, cfg, scored, calib)
    res["dose"] = dose_analysis(units, stats, man, cfg)
    res["dose_verdict"] = dose_verdict(res["dose"], cfg)
    res["k_table"] = k_table(stat_list, rep, man, cfg, failed)
    res["geomeans"] = geomeans(stat_list, man, cfg, failed, notes)
    res["cold_dose"] = cold_dose(stat_list, man, cfg)
    dfk: dict[str, dict] = {}
    for c in res["cold_dose"]:
        e = dfk.setdefault(c["kernel"], {"max_added": c["max_added"], "unit": c["unit"]})
        e["max_added"] = max(e["max_added"], c["max_added"])
    res["delta_fence_kernels"] = dict(sorted(dfk.items()))
    res["delta_controls_failed"] = [f"{s['job']} {s['case']}: {', '.join(s['delta_controls_failed'])}"
                                    for s in stat_list if s.get("delta_controls_failed")]
    res["_manifest"] = man
    return res


def write_outputs(res: dict, out: pathlib.Path, plots_dir: pathlib.Path) -> list[pathlib.Path]:
    man = res.pop("_manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out.with_suffix(".json"), out.with_suffix(".md")
    jpath.write_text(json.dumps(res, indent=1, default=str) + "\n")
    mpath.write_text(markdown(res))
    return [jpath, mpath, *write_csvs(res, man, res["config"], plots_dir)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw", nargs="*", type=pathlib.Path, help="job dirs (results/raw/runpod/<job>/ or its out/)")
    ap.add_argument("--manifest", type=pathlib.Path, default=ROOT / "results" / "p9-variants.json")
    ap.add_argument("--config", "--prereg-config", dest="config", type=pathlib.Path,
                    default=ROOT / "results" / "p9-prereg-config.json")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="output prefix: writes OUT.json and OUT.md (default results/p9-timing, "
                         "or results/p9-predictions with --predictions)")
    ap.add_argument("--plots-dir", type=pathlib.Path, default=None,
                    help="default: <dirname(--out)>/p9-plots when --out is given, else results/p9-plots")
    ap.add_argument("--plots", action="store_true", help="also draw the PNGs (eval/p9_plots.py)")
    ap.add_argument("--predictions", action="store_true",
                    help="write the pre-registered experiment R and dose predictions (manifest + config only)")
    a = ap.parse_args(argv)
    if a.predictions:
        out = a.out or ROOT / "results" / "p9-predictions"
        pr = predictions(Manifest(json.loads(a.manifest.read_text()), load_config(a.config)["baseline"]),
                         load_config(a.config))
        pr["manifest_sha256"], pr["config_sha256"] = sha256(a.manifest), sha256(a.config)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(pr, indent=1) + "\n")
        out.with_suffix(".md").write_text(predictions_md(pr))
        print(f"wrote {out.with_suffix('.md')}\nwrote {out.with_suffix('.json')}")
        return 0
    if not a.raw:
        ap.error("give at least one RAW_DIR (or --predictions)")
    out = a.out or ROOT / "results" / "p9-timing"
    plots_dir = a.plots_dir or (out.parent / "p9-plots" if a.out else ROOT / "results" / "p9-plots")
    res = analyze(a.raw, a.manifest, a.config)
    paths = write_outputs(res, out, plots_dir)
    if a.plots:
        sys.path.insert(0, str(ROOT / "eval"))
        import p9_plots
        paths += p9_plots.draw_all(plots_dir, plots_dir)
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
