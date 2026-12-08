#!/usr/bin/env python3
"""Build a submit-ready P9 timing bundle (hw/p9/README.md section 2). Light: no GPU, no submission.

    python3 hw/p9/bundle.py --desc DESC.json                       # -> build/jobs/p9/<job>/
    python3 hw/p9/bundle.py --job p9-pilot-h100 --gpu h100 --kernels coop_c1,pingpong_c1 \
        --shapes 4096x4096x64 --data-seeds 1 --L 64 --controls-only
    python3 hw/p9/bundle.py --desc DESC.json --dry                 # + run_job.py --fake locally

Inputs: (a) the variant manifest results/p9-variants.json (README section 5); (b) the job
description: a JSON file (--desc) and/or the CLI (the CLI wins):

    {"job": "p9-pilot-h100", "gpu": "h100", "order_seed": 9000, "note": "...",
     "defaults": {"rounds": 200, "warmup_s": 1.0, "time_budget_s": 60, "case_timeout_s": 120},
     "controls_only": false,            # true: baseline, aa, cold1/2/4 (+ native for gemm) only
     "variants": null,                  # or a list of names (aliases allowed) for every kernel
     "launch_us": null,                 # per-launch GPU time guess for the estimate (else the table)
     "target_batch_ms": 1.0,            # L = ceil(target / launch_us) when a kernel gives no L
     "kernels": [{"kernel": "coop_c1",
                  "shapes": ["4096x4096x64"],     # default: the manifest's shapes
                  "data_seeds": [1],              # default [1]
                  "L": 64,                        # or {"<shape>": L}; default from target_batch_ms
                  "variants": null, "rounds": null, "time_budget_s": null,
                  "launch_us": null}]}            # or {"<shape>": us}

(c) agent A's binaries build/p9/bin/gemm_time_<kernel> (+ build/p9/bin/build.json), (d) the
launchers the wrappers import (hw/triton -> lib/triton, hw/tilelang -> lib/tilelang, runner/fig2.py
+ hw/triton/trdrv.py -> lib/fig2) and hw/p9/*.py, (e) the cubins (cubins/<kernel>/<variant>.cubin,
one file per distinct sha256: `aa` shares the baseline's file). The baseline of a kernel is the
manifest's "baseline" (default "shipped"; fig2.sm_90a: "none"). A variant with a false gate is
refused unless its gates carry "accepted" or it is requested by name (noted in bundle.json).

Writes job.json (README section 2; `native` added to gemm cases; the client timeout = max(120 s,
1.5 x the estimate + 30 s), at most 480 s; defaults.job_budget_s = that timeout - 20 s, so run_job.py
shortens late cases and ends, with env.json and run_job.json written, before the worker kills it) and bundle.json
(sha256 of every file, the estimate, the sources). Refuses when the estimated run time exceeds
450 s, the client timeout would exceed 480 s, or the request would pass Runpod's 10 MB payload limit
(tar.gz packed exactly as runpod/client.py packs it, base64). Prints the client command (never runs
it). --dry then runs `python3 -m hw.p9.run_job --fake` on the bundle (out to build/jobs/p9/<job>.dry/)
and checks that every case left a case record.

harness_args written here (the wrappers' docstrings define them): gemm {"binary", "entry"} (entry:
the manifest's, checked against build.json configs.<kernel>.gate.entry, the timer's own kernel);
triton {"lib", "launch", "kernel", "shape_name", "launch_ref"} (launch/triton/<kernel>.json = the
kernel's entry of the P7 part manifest named by the manifest's launch_ref); tilelang {"lib",
"kernel", "launch_ref"}; fig2 {"lib", "entry", "rare_iterations", "launch_ref"}.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

F = pathlib.Path(__file__).resolve().parents[2]
if str(F) not in sys.path:
    sys.path.insert(0, str(F))

MAX_EST_S = 450
MAX_TIMEOUT_S = 480
PAYLOAD_LIMIT = 10 * 1000 * 1000
ENVELOPE = 2048
RETURN_LIMIT = 8 * 1024 * 1024      # the worker handler returns at most this much (text, else gzip)
COLD_START_S = 60
CONTROLS = ("aa", "cold1", "cold2", "cold4")     # with the baseline
LAUNCH_US = {"gemm": 40.0, "triton": 60.0, "tilelang": 30.0, "fig2": 30.0}   # coarse guesses
SETUP_S = {"gemm": 3.0, "triton": 6.0, "tilelang": 4.0, "fig2": 6.0}        # process + inputs + reference
PY_ENQUEUE_US = 4.0                 # a Python launch costs about this much host time (host-bound floor)
BATCH_OVERHEAD_MS = 0.15            # per batch: events, sync, the record
JOB_OVERHEAD_S = 15.0               # env snapshots, device probe, sha256 checks, sampler stop
RECORD_BYTES = 340
TIMEOUT_FACTOR = 1.5                # client timeout = estimate x this + 30 s (the per-launch guess may be off)
MIN_TIMEOUT_S = 120
BUDGET_MARGIN_S = 20                # job_budget_s = client timeout - this (run_job's env end + run_job.json)
P9_FILES = ("rounds.py", "run_job.py", "envlog.py", "time_triton.py", "time_tilelang.py", "time_fig2.py")
LIBS = {"triton": [("hw/triton/run.py", "lib/triton/run.py"), ("hw/triton/trdrv.py", "lib/triton/trdrv.py"),
                   ("hw/triton/trlayout.py", "lib/triton/trlayout.py"), ("hw/triton/trspec.py", "lib/triton/trspec.py"),
                   ("hw/triton/trref.py", "lib/triton/trref.py")],
        "tilelang": [("hw/tilelang/run.py", "lib/tilelang/run.py"), ("hw/tilelang/cudrv.py", "lib/tilelang/cudrv.py")],
        "fig2": [("runner/fig2.py", "lib/fig2/fig2.py"), ("hw/triton/trdrv.py", "lib/fig2/trdrv.py")]}


class Refused(Exception):
    pass


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ shapes

def parse_shape(harness: str, s: str, launch_entry: dict | None = None) -> tuple[list, str | None]:
    """(job shape, triton manifest shape name) of a manifest shape string."""
    if harness == "gemm":
        return [int(x) for x in s.split("x")], None
    if harness == "tilelang":
        return [], None
    if harness == "fig2":
        m = re.fullmatch(r"it(\d+)_rare(\d+)", s) or re.fullmatch(r"(\d+)x(\d+)", s)
        if not m:
            raise Refused(f"fig2 shape {s!r}: expected it<n>_rare<k> or <n>x<k>")
        return [int(m.group(1)), int(m.group(2))], None
    if harness == "triton":
        for sh in (launch_entry or {}).get("shapes", []):
            if sh["name"] == s:
                return list(sh["args"].values()), sh["name"]
        raise Refused(f"triton shape {s!r} is not in the P7 part manifest "
                      f"({[x['name'] for x in (launch_entry or {}).get('shapes', [])]})")
    raise Refused(f"unknown harness {harness!r}")


# ------------------------------------------------------------------ description

def load_desc(args) -> dict:
    d = {}
    if args.desc:
        d = json.loads(pathlib.Path(args.desc).read_text())
    d.setdefault("defaults", {})
    for k, a in (("job", args.job), ("gpu", args.gpu), ("order_seed", args.order_seed), ("note", args.note),
                 ("launch_us", args.launch_us), ("target_batch_ms", args.target_batch_ms)):
        if a is not None:
            d[k] = a
    for k, a in (("rounds", args.rounds), ("warmup_s", args.warmup_s), ("time_budget_s", args.time_budget_s),
                 ("case_timeout_s", args.case_timeout_s)):
        if a is not None:
            d["defaults"][k] = a
    if args.controls_only:
        d["controls_only"] = True
    if args.variants:
        d["variants"] = args.variants.split(",")
    if args.kernels:
        ks = []
        for k in args.kernels.split(","):
            item = {"kernel": k}
            if args.shapes:
                item["shapes"] = args.shapes.split(",")
            if args.data_seeds:
                item["data_seeds"] = [int(x) for x in args.data_seeds.split(",")]
            if args.L:
                item["L"] = args.L
            ks.append(item)
        d["kernels"] = ks
    for k in ("job", "gpu", "kernels"):
        if not d.get(k):
            raise Refused(f"the job description has no {k!r} (--desc or --{k})")
    d.setdefault("order_seed", 9000)
    defaults = {"rounds": 200, "warmup_s": 1.0, "time_budget_s": 60, "case_timeout_s": 120}
    d["defaults"] = defaults | d["defaults"]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", d["job"]):
        raise Refused(f"job name {d['job']!r}: use letters, digits, . _ -")
    return d


def per_shape(v, shape: str):
    return v.get(shape) if isinstance(v, dict) else v


def failed_gates(v: dict) -> list[str]:
    """The gates of a manifest variant that are false ("accepted" is not a gate)."""
    return sorted(g for g, x in (v.get("gates") or {}).items() if x is False and g != "accepted")


def select_variants(mk: dict, want: list | None, controls_only: bool) -> tuple[list[dict], list[str]]:
    """(the manifest variants of a kernel to time, each SASS once, the baseline first and `aa` (a second
    load of the baseline's cubin) second; notes). The baseline is mk["baseline"] (default "shipped").
    A variant with a false gate is refused, unless its gates carry `accepted` (coordinator-accepted) or
    it is requested by name (want); either way bundle.json notes it."""
    base = mk.get("baseline", "shipped")
    vs = list(mk.get("variants", []))
    byname = {v["name"]: v for v in vs}
    if base not in byname:
        raise Refused(f"{mk['kernel']}: the manifest has no baseline variant {base!r}")
    alias = {a: v["name"] for v in vs for a in v.get("aliases", [])}
    requested = set()
    if controls_only:
        names = [n for n in (base,) + CONTROLS if n in byname or n == "aa"]
    elif want:
        names = []
        for n in want:
            if n == "native":
                continue
            if n == "shipped" and "shipped" not in byname and "shipped" not in alias:
                n = base       # "shipped" stands for the baseline
            m = n if n in byname else alias.get(n)
            if m is None and n != "aa":
                raise Refused(f"{mk['kernel']}: no variant {n!r} (have {sorted(byname)}, aliases {sorted(alias)})")
            m = m or n
            requested.add(m)
            if m not in names:
                names.append(m)
        if base not in names:
            names.insert(0, base)
    else:
        names = [v["name"] for v in vs]
    if "aa" not in names and (controls_only or not want or "aa" in want):
        names.insert(1, "aa")
    out, notes = [], []
    for n in sorted(names, key=lambda x: (x != base, x != "aa", names.index(x))):
        if n == "aa" and "aa" not in byname:
            s = byname[base]
            out.append({"name": "aa", "cubin": s["cubin"], "cubin_sha256": s.get("cubin_sha256"),
                        "expect": s.get("expect", "exact"), "role": "control",
                        "added_by": f"bundle ({base} loaded twice)"})
            continue
        v = byname[n]
        bad = failed_gates(v)
        if bad:
            acc = (v.get("gates") or {}).get("accepted")
            if acc:
                notes.append(f"{mk['kernel']}.{n}: failed gates {bad}, accepted ({acc})")
            elif n in requested:
                notes.append(f"{mk['kernel']}.{n}: failed gates {bad}, included because it was requested by name")
            elif n == base:
                raise Refused(f"{mk['kernel']}: the baseline {n} has failed gates {bad}")
            else:
                raise Refused(f"{mk['kernel']}.{n}: failed gates {bad} (not accepted; request it by name "
                              "to time it anyway)")
        out.append(v)
    return out, notes


# ------------------------------------------------------------------ the bundle

class Builder:
    def __init__(self, dest: pathlib.Path, root: pathlib.Path = F):
        self.dest, self.root = dest, root
        self.files: dict[str, str] = {}
        self.by_sha: dict[str, str] = {}

    def copy(self, src, rel: str) -> str:
        src = pathlib.Path(src)
        if not src.is_absolute():
            src = self.root / src
        if not src.is_file():
            raise Refused(f"missing file {src}")
        to = self.dest / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, to)
        self.files[rel] = sha256(to)
        return rel

    def text(self, rel: str, s: str) -> str:
        if rel in self.files and self.files[rel] != hashlib.sha256(s.encode()).hexdigest():
            raise Refused(f"two different contents for {rel} (two launch_refs with one kernel name?)")
        to = self.dest / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(s)
        self.files[rel] = sha256(to)
        return rel

    def cubin(self, src: str, kernel: str, name: str, want_sha: str | None) -> str:
        p = pathlib.Path(src) if os.path.isabs(src) else self.root / src
        if not p.is_file():
            raise Refused(f"{kernel}.{name}: cubin {src} missing")
        h = sha256(p)
        if want_sha and h != want_sha:
            raise Refused(f"{kernel}.{name}: {src} sha256 {h[:12]} != manifest {want_sha[:12]}")
        if h in self.by_sha:
            return self.by_sha[h]
        rel = self.copy(p, f"cubins/{kernel}/{name}.cubin")
        self.by_sha[h] = rel
        return rel


def estimate_case(case: dict, defaults: dict, launch_us: float) -> dict:
    p = defaults | {k: case[k] for k in ("rounds", "warmup_s", "time_budget_s", "case_timeout_s") if k in case}
    V = len(case["variants"])
    per_launch = launch_us if case["harness"] == "gemm" else max(launch_us, PY_ENQUEUE_US)
    batch_ms = case["L"] * per_launch / 1e3 + BATCH_OVERHEAD_MS
    rounds_s = (p["rounds"] + 1) * (V + 1) * batch_ms / 1e3
    capped = min(rounds_s, float(p["time_budget_s"]) + (V + 1) * batch_ms / 1e3)
    warm = max(float(p["warmup_s"]), V * batch_ms / 1e3)
    checks = 2 * V * 0.05
    total = SETUP_S[case["harness"]] + checks + warm + capped
    batches = math.floor(capped * 1e3 / batch_ms) if batch_ms else 0
    bound = SETUP_S[case["harness"]] + checks + warm + float(p["time_budget_s"]) + 2 * (V + 1) * batch_ms / 1e3
    return {"seconds": round(total, 1), "bound_s": round(bound, 1), "batch_ms": round(batch_ms, 3),
            "rounds_s": round(rounds_s, 1),
            "budget_bound": rounds_s > float(p["time_budget_s"]), "records_bytes": (batches + 4 * V) * RECORD_BYTES,
            "launch_us": launch_us, "case_timeout_s": p["case_timeout_s"],
            "timeout_short": total > float(p["case_timeout_s"])}


def build(desc: dict, manifest: dict, dest: pathlib.Path, bin_dir: pathlib.Path, root: pathlib.Path = F) -> dict:
    """Write the bundle; returns {"job", "estimate", "client_timeout_s", ...}. Raises Refused."""
    kernels = {k["kernel"]: k for k in manifest.get("kernels", [])}
    gpu = desc["gpu"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    b = Builder(dest, root)
    defaults = dict(desc["defaults"])
    cases, harnesses, notes = [], set(), []
    gemm_binaries, gemm_entries = {}, {}
    for kd in desc["kernels"]:
        name = kd["kernel"]
        if name not in kernels:
            raise Refused(f"kernel {name!r} is not in the variant manifest (have {sorted(kernels)})")
        mk = kernels[name]
        if mk.get("gpu") not in (None, gpu):
            raise Refused(f"{name} is a {mk.get('gpu')} kernel; the job is for {gpu}")
        h = mk["harness"]
        harnesses.add(h)
        ref = mk.get("launch_ref")
        launch_entry, ha = None, {}
        if h == "gemm":
            src = bin_dir / f"gemm_time_{name}"
            if name not in gemm_binaries:
                bj = bin_dir / "build.json"     # agent A's build record: the binary's sha256 and gate
                cfg = (json.loads(bj.read_text()).get("configs") or {}).get(name) if bj.is_file() else None
                if cfg is not None:
                    if cfg.get("ok") is False:
                        raise Refused(f"{name}: build.json marks gemm_time_{name} as not ok")
                    if cfg.get("sha256") and src.is_file() and sha256(src) != cfg["sha256"]:
                        raise Refused(f"{name}: {src} sha256 differs from build.json")
                gemm_binaries[name] = b.copy(src, f"bin/gemm_time_{name}")
                gemm_entries[name] = ((cfg or {}).get("gate") or {}).get("entry")
            entry = mk.get("entry") or gemm_entries[name]
            if gemm_entries[name] and entry != gemm_entries[name]:
                raise Refused(f"{name}: the manifest's entry differs from build.json configs.{name}.gate.entry "
                              "(the timer refuses a spec whose entry is not its own kernel)")
            if not entry:
                raise Refused(f"{name}: no entry (neither the manifest nor build.json gives one)")
            ha = {"binary": gemm_binaries[name], "entry": entry}
        elif h == "triton":
            if not ref:
                raise Refused(f"{name}: a triton kernel needs a launch_ref")
            pm = json.loads((root / ref["part"] / "manifest.json").read_text())
            launch_entry = pm["kernels"][ref["kernel"]]
            keep = {k: v for k, v in launch_entry.items() if k not in ("variants", "profile", "instrumented")}
            keep["launch_ref"] = ref
            rel = b.text(f"launch/triton/{ref['kernel']}.json", json.dumps(keep, indent=1) + "\n")
            ha = {"lib": "lib/triton", "launch": rel, "kernel": ref["kernel"], "launch_ref": ref}
        elif h == "tilelang":
            tk = (ref or {}).get("kernel") or mk.get("corpus_kernel") or name
            ha = {"lib": "lib/tilelang", "kernel": tk, "launch_ref": ref}
            tl_src = (root / "hw/tilelang/run.py").read_text()
            if f'"{tk}"' not in tl_src:
                raise Refused(f"{name}: {tk} is not a launch spec of hw/tilelang/run.py (SPECS)")
        elif h == "fig2":
            ha = {"lib": "lib/fig2", "entry": "fig2", "launch_ref": ref}
        else:
            raise Refused(f"{name}: unknown harness {h!r}")
        variants, vnotes = select_variants(mk, kd.get("variants") or desc.get("variants"),
                                           bool(desc.get("controls_only")))
        notes += vnotes
        base = mk.get("baseline", "shipped")
        jv = []
        for v in variants:
            jv.append({"name": v["name"], "cubin": b.cubin(v["cubin"], name, v["name"], v.get("cubin_sha256")),
                       "expect": v.get("expect", "exact")})
        if h == "gemm":
            at = 2 if len(jv) >= 2 and jv[1]["name"] == "aa" else 1     # after the baseline (and aa)
            jv.insert(at, {"name": "native", "builtin": True, "expect": "exact"})
        shapes = kd.get("shapes") or mk.get("shapes") or ([""] if h == "tilelang" else [])
        if not shapes:
            raise Refused(f"{name}: no shapes")
        for s in shapes:
            if mk.get("shapes") and s and s not in mk["shapes"]:
                notes.append(f"{name}: shape {s} is not in the manifest's shapes {mk['shapes']}")
            shape, shape_name = parse_shape(h, s, launch_entry)
            sha = dict(ha)
            if h == "triton":
                sha["shape_name"] = shape_name
            if h == "fig2":
                from runner import fig2 as _fig2
                flags = _fig2.rare_pattern(shape[0], shape[1])
                sha["rare_iterations"] = [i for i, f in enumerate(flags) if f]
            if h == "tilelang" and not s:
                s = "compiled"
            launch_us = per_shape(kd.get("launch_us"), s) or desc.get("launch_us") or LAUNCH_US[h]
            L = per_shape(kd.get("L"), s)
            if not L:
                L = max(1, math.ceil(float(desc.get("target_batch_ms", 1.0)) * 1e3 / float(launch_us)))
            for seed in kd.get("data_seeds") or [1]:
                c = {"case": f"{name}/{s}/s{seed}", "harness": h, "kernel": name, "arch": mk.get("arch"),
                     "shape": shape, "data_seed": int(seed), "L": int(L)}
                for k in ("rounds", "warmup_s", "time_budget_s", "case_timeout_s"):
                    if kd.get(k) is not None:
                        c[k] = kd[k]
                c.update({"baseline": base, "harness_args": sha, "variants": jv})
                c["_launch_us"] = float(launch_us)
                cases.append(c)
    names = [c["case"] for c in cases]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise Refused(f"duplicate case names {dup}")

    # launchers and the P9 modules
    for hname in sorted(harnesses):
        for src, rel in LIBS.get(hname, []):
            b.copy(src, rel)
    for f in P9_FILES:   # all of them, always (time_tilelang imports time_triton's variant_keys)
        b.copy(f"hw/p9/{f}", f"hw/p9/{f}")
    if "gemm" in harnesses:
        b.copy("hw/p9/gemm_spec.py", "hw/p9/gemm_spec.py")
        if (bin_dir / "build.json").is_file():
            b.copy(bin_dir / "build.json", "bin/build.json")
    b.text("hw/__init__.py", "")
    b.text("hw/p9/__init__.py", "")

    # estimate, limits
    est = {}
    for c in cases:
        est[c["case"]] = estimate_case(c, defaults, c.pop("_launch_us"))
    total = round(sum(e["seconds"] for e in est.values()) + JOB_OVERHEAD_S, 1)
    if total > MAX_EST_S:
        raise Refused(f"estimated run time {total} s > {MAX_EST_S} s: split the job "
                      f"({', '.join(f'{k} {v['seconds']} s' for k, v in est.items())})")
    timeout = int(min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, math.ceil(total * TIMEOUT_FACTOR + 30))))
    defaults["job_budget_s"] = timeout - BUDGET_MARGIN_S
    job = {"schema": "p9-job/1", "job": desc["job"], "gpu": gpu, "order_seed": int(desc["order_seed"]),
           "defaults": defaults, "cases": cases}
    b.text("job.json", json.dumps(job, indent=1) + "\n")
    records_bytes = sum(e["records_bytes"] for e in est.values())
    if records_bytes > RETURN_LIMIT:
        notes.append(f"records.jsonl may be ~{records_bytes / 1e6:.1f} MB > the handler's {RETURN_LIMIT / 1e6:.1f} MB "
                     "text limit: it comes back gzip+base64 (still fine below ~50 MB raw)")
    bound = sum(e["bound_s"] for e in est.values()) + JOB_OVERHEAD_S
    if bound > defaults["job_budget_s"]:
        notes.append(f"if every case ran to its time_budget_s the job would need {bound:.0f} s > job_budget_s "
                     f"{defaults['job_budget_s']}: run_job.py would shorten the late cases' time budgets")
    for k, e in est.items():
        if e["timeout_short"]:
            notes.append(f"{k}: estimated {e['seconds']} s > case_timeout_s {e['case_timeout_s']}")
    meta = {"job": desc["job"], "gpu": gpu, "note": desc.get("note"), "files": dict(sorted(b.files.items())),
            "estimate": {"total_s": total, "client_timeout_s": timeout, "cases": est,
                         "records_bytes": records_bytes},
            "sources": {"manifest_sha256": manifest.get("_sha256"), "bin_dir": str(bin_dir)}, "notes": notes}
    (dest / "bundle.json").write_text(json.dumps(meta, indent=1) + "\n")

    from hw.assemble_bundle import pack
    packed = pack(dest)
    req = len(base64.b64encode(packed)) + ENVELOPE
    if req > PAYLOAD_LIMIT:
        raise Refused(f"the request would be {req} bytes > {PAYLOAD_LIMIT} (tar.gz {len(packed)} bytes)")
    return {"job": desc["job"], "gpu": gpu, "cases": len(cases), "estimate_s": total, "client_timeout_s": timeout,
            "tar_gz_bytes": len(packed), "request_bytes": req, "records_bytes_est": records_bytes, "notes": notes}


def client_command(res: dict, dest: pathlib.Path, note: str | None) -> tuple[str, float]:
    ep = json.loads((F / "runpod/endpoints.json").read_text())[res["gpu"]]
    worst = (res["client_timeout_s"] + COLD_START_S + 5) * ep["usd_per_s"]
    rel = dest.relative_to(F) if dest.is_relative_to(F) else dest
    cmd = (f"python3 runpod/client.py run --gpu {res['gpu']} --bundle {rel} --timeout {res['client_timeout_s']} "
           f"--max-wait 900 --note {shlex.quote(note or 'P9 timing ' + res['job'])} "
           f"-- python3 -m hw.p9.run_job --job job.json --out out")
    return cmd, worst


def dry_run(dest: pathlib.Path, extra: list[str] | None = None) -> dict:
    """run_job.py --fake on the bundle, out to <dest>.dry/out; every case must leave a case record."""
    out = dest.parent / f"{dest.name}.dry" / "out"
    if out.exists():
        shutil.rmtree(out)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(dest))
    p = subprocess.run([sys.executable, "-m", "hw.p9.run_job", "--job", str(dest / "job.json"), "--out", str(out),
                        "--fake"] + list(extra or []), cwd=dest, env=env, capture_output=True, text=True,
                       timeout=MAX_TIMEOUT_S + 60)
    job = json.loads((dest / "job.json").read_text())
    recs = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines() if x.strip()] \
        if (out / "records.jsonl").exists() else []
    case_recs = {r["case"]: r for r in recs if r.get("rec") == "case"}
    missing = [c["case"] for c in job["cases"] if c["case"] not in case_recs]
    return {"exit": p.returncode, "out": str(out), "records": len(recs), "missing_case_records": missing,
            "cases_ok": sum(1 for r in case_recs.values() if r.get("ok")), "cases": len(job["cases"]),
            "errors": {k: r.get("error") for k, r in case_recs.items() if r.get("error")},
            "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-1500:]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desc", help="job description JSON")
    ap.add_argument("--manifest", default=str(F / "results/p9-variants.json"))
    ap.add_argument("--bin-dir", default=str(F / "build/p9/bin"))
    ap.add_argument("--dest", help="bundle dir (default build/jobs/p9/<job>)")
    ap.add_argument("--job")
    ap.add_argument("--gpu", choices=("h100", "b200"))
    ap.add_argument("--order-seed", type=int)
    ap.add_argument("--note")
    ap.add_argument("--kernels", help="comma-separated kernels (replaces the description's)")
    ap.add_argument("--shapes", help="comma-separated shapes for --kernels")
    ap.add_argument("--data-seeds", help="comma-separated data seeds for --kernels")
    ap.add_argument("--L", type=int, help="launches per batch for --kernels")
    ap.add_argument("--variants", help="comma-separated variant names (every kernel)")
    ap.add_argument("--controls-only", action="store_true", help="baseline, aa, native, cold1/2/4 only (the pilot)")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--warmup-s", type=float)
    ap.add_argument("--time-budget-s", type=float)
    ap.add_argument("--case-timeout-s", type=float)
    ap.add_argument("--launch-us", type=float, help="per-launch GPU time guess (us) for L and the estimate")
    ap.add_argument("--target-batch-ms", type=float)
    ap.add_argument("--dry", action="store_true", help="also run run_job.py --fake on the bundle (no GPU)")
    args = ap.parse_args(argv)
    try:
        desc = load_desc(args)
        mpath = pathlib.Path(args.manifest)
        if not mpath.is_file():
            raise Refused(f"no variant manifest {mpath} (agent C's results/p9-variants.json)")
        manifest = json.loads(mpath.read_text())
        manifest["_sha256"] = sha256(mpath)
        if manifest.get("schema") != "p9-variants/1":
            raise Refused(f"{mpath}: schema {manifest.get('schema')!r}, expected 'p9-variants/1'")
        dest = pathlib.Path(args.dest) if args.dest else F / "build/jobs/p9" / desc["job"]
        res = build(desc, manifest, dest, pathlib.Path(args.bin_dir))
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    cmd, worst = client_command(res, dest, desc.get("note"))
    print(json.dumps(res, indent=1))
    print(f"bundle: {dest}  ({res['tar_gz_bytes'] / 1e6:.2f} MB tar.gz, {res['request_bytes'] / 1e6:.2f} MB request)")
    print(f"estimated run time {res['estimate_s']} s; client timeout {res['client_timeout_s']} s; "
          f"worst case ${worst:.2f} (timeout + {COLD_START_S} s cold start + 5 s idle)")
    print(f"client command (coordinator, from {F}; not run here):\n  {cmd}")
    if args.dry:
        d = dry_run(dest)
        print(json.dumps({k: v for k, v in d.items() if k not in ("stdout_tail",)}, indent=1))
        if d["exit"] != 0 or d["missing_case_records"]:
            print("dry run FAILED", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
