#!/usr/bin/env python3
"""P11 scorer: applies the rules frozen in results/p11-prereg.md (§5) to GPU job outputs. Never score by hand.

    .venv/bin/python eval/p11_score.py {flashinfer|hopper} RESULT.json [RESULT.json ...] [--md OUT.md] [--json OUT.json]

RESULT.json is a job's out/result.json (from results/raw/runpod/<job id>/...). FlashInfer jobs are pooled per GPU UUID.
The rules, as implemented here (prereg §5 states them in words; the two must agree):

FlashInfer (C4), tool "p11-flashinfer run.py":
  * Job validity (§5.1): not dry; one GPU UUID; status not refused/smoke_failed; smoke_ok; every smoke gate a dict of
    trues (a non-dict gate = a failed process); no component with status other than ok/timeout (timeouts are
    tolerated: their flushed calls count, and they are listed); in every cell with >= 1 control, caught == injected,
    injected - exact <= nonmodal_calls (a real disagreement landing in a control call makes it inexact); no golden
    failure; every cross check has modal_equal and inputs_equal (ref_out_fnv_equal is reported only).
  * Disagreement = a non-modal whole-output hash in a non-control call, per (job, phase, arm, shape)
    (summary.<phase>.<arm>.<shape>.nonmodal_calls). Calls = calls - control_injected.
  * Positive control, per job: "reproduced" when, at b64 or b128 in the main phase, pos vs pos_fixed has one-sided
    Fisher p < 0.01 (at equal N about 7 vs 0). b33 is a dose point. Rates are printed beside upstream's.
  * Per general shape; classes: clean (unclustered split 1) g64, g128, t128; clustered b32, b16, t64.
      positive (rule met): none >= 3 main disagreements on EACH of >= 2 UUIDs; patched 0 (main and smoke);
                   patched pooled calls >= 0.9 x none pooled calls; pooled one-sided Fisher p < 0.01.
                   clean -> "positive (rule met)"; clustered -> "non-deterministic, cause not attributed".
      null:        none 0 in main AND smoke, pooled over valid jobs -> 95 % bound per call 1 - 0.05**(1/N);
                   "calibrated" if the positive control reproduced in EVERY valid job pooled; else "uncalibrated".
                   The number of UUIDs is printed (a one-UUID null says so).
      mixed:       anything else -> reported, no claim. Flag "patched not clean" when patched >= 1 (main or smoke).
  * Cells with no injected control (e.g. a process that hung before any control) are excluded and noted.
  * pos_fixed >= 1 disagreement is flagged "pos_fixed not clean" (report only).
  * Gates for later jobs, read from the LAST file given (pass J2, then J3): J3 needs that job valid with the positive
    control reproduced. J4 needs that job valid and some general shape with none >= 1 disagreement pooled (main or
    smoke) while patched has 0 there.

Hopper WAR (C3 rung 3 and the #3529 existence control), job "p11_j1_hopper_war" (one H100 job = one UUID):
  * Job validity: not dry, one GPU UUID, bundle_check ok, smoke_ok. A component counts only if its status is ok.
  * #3529 reproduced: controls ok and none.bad_launches >= 1 with fenced.bad_launches == 0. k/n per arm reported.
  * Litmus anchor (war under W) reproduced: none.weak_launches >= 1; pf_r valid >= 1 with weak_launches == 0.
  * Twin cell (timing x condition x NLD), none vs fenced:
      stale (rule met): controls ok; none >= 3 bad launches, other_regs == 0, stale_regs >= 1; no timeouts or invalid
                   launches in either arm; fenced 0 bad at >= 0.9 x none's launches; one-sided Fisher p < 0.01.
                   Under X additionally x_overlapped == launches in both arms. One UUID: rung-3 evidence only.
      null:        none 0 bad -> 95 % bound per launch (the unit of H§8.6); per hand-off printed as secondary.
                   Under W "anchored" when the litmus anchor reproduced in the same job.
      anomaly / controls failed / mixed: reported, no claim.
  * X proven for NLD n: pilot config s64_w4_k4096 (NLD 4) or s128_w4_k4096 (NLD 8) overlapped on all of its n > 0
    launches, AND the negative control s64_w4_k2048 ran (n > 0) with 0 overlapped.
  * G1 (gate for J5/J6): a twin_rotary cell "stale (rule met)" under quiet, or under X with X proven for that NLD.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict

CLEAN = ("g64", "g128", "t128")
CLUSTERED = ("b32", "b16", "t64")
GENERAL = CLEAN + CLUSTERED
PINNED = ("b33", "b64", "b128")
POS_SHAPES = ("b64", "b128")
UPSTREAM_POS = {"b33": (0, 3000), "b64": (3, 3000), "b128": (19, 3000)}  # #6138, B200, pre-fix pinned
PILOT_FOR_NLD = {"4": "s64_w4_k4096", "8": "s128_w4_k4096"}
PILOT_NEG = "s64_w4_k2048"


def fisher_one_sided(a: int, n1: int, b: int, n2: int) -> float:
    """P(X >= a), X ~ Hypergeometric(N=n1+n2, K=a+b, draws=n1): arm 1 (a of n1) more often than arm 2 (b of n2)."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    N, K = n1 + n2, a + b
    if K == 0:
        return 1.0

    def logc(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    lo, hi = max(0, K - n2), min(K, n1)
    denom = logc(N, n1)
    p = 0.0
    for x in range(max(a, lo), hi + 1):
        p += math.exp(logc(K, x) + logc(N - K, n1 - x) - denom)
    return min(1.0, p)


def zero_bound(n: int) -> float:
    return 1.0 - 0.05 ** (1.0 / n) if n > 0 else 1.0


def cp_interval(k: int, n: int):
    """Two-sided 95 % Clopper-Pearson interval (needs scipy; .venv has it)."""
    if n == 0:
        return (0.0, 1.0)
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return (lo, hi)


def gpu_of(d: dict) -> dict:
    """FlashInfer's run.py writes gpu = {name, uuid, ...}; hopper_war's writes gpu = {nvidia_smi: [{name, uuid, ...}]}.
    A Runpod worker has one GPU; anything else is refused (the UUID would be ambiguous)."""
    g = d.get("gpu") or {}
    if "nvidia_smi" in g:
        lst = g.get("nvidia_smi") or []
        return lst[0] if len(lst) == 1 else {"name": f"{len(lst)} GPUs", "uuid": "?"}
    return g


def uuid_of(d: dict) -> str:
    return gpu_of(d).get("uuid") or "?"


# ----------------------------------------------------------------------------------------------- FlashInfer (C4)

def fi_validity(d: dict, allow_dry: bool = False) -> tuple[list[str], list[str]]:
    """Returns (errors, notes). Any error makes the job invalid."""
    errs, notes = [], []
    if d.get("tool") != "p11-flashinfer run.py":
        errs.append(f"tool {d.get('tool')!r}")
    if d.get("dry") and not allow_dry:
        errs.append("dry run")
    if uuid_of(d) == "?" and not allow_dry:
        errs.append("no single GPU UUID")
    if d.get("status") in ("refused", "smoke_failed", "running", None):
        errs.append(f"status {d.get('status')!r}")
    if not d.get("smoke_ok"):
        errs.append("smoke not ok")
    for key, g in (d.get("gates") or {}).items():
        if not isinstance(g, dict):
            errs.append(f"gate {key}: {g!r}")
            continue
        bad = [k for k, v in g.items() if v is not True]
        if bad:
            errs.append(f"gate {key}: {','.join(bad)}")
    for c in d.get("components") or []:
        st = c.get("status")
        if st == "timeout":
            notes.append(f"timeout: component {c.get('k')} {c.get('phase')}:{c.get('arm')}:"
                         f"{','.join(c.get('shapes') or [])} (flushed calls kept)")
        elif st != "ok":
            errs.append(f"component {c.get('k')} {c.get('phase')}:{c.get('arm')} status {st!r}")
    for phase, arms in (d.get("summary") or {}).items():
        for arm, shapes in arms.items():
            for shape, s in shapes.items():
                inj, cau, exa = s.get("control_injected", 0), s.get("control_caught", 0), s.get("control_exact", 0)
                if inj < 1:
                    notes.append(f"cell {phase}:{arm}:{shape}: no control injected (cell excluded; "
                                 f"{s.get('calls', 0)} calls)")
                elif cau != inj:
                    errs.append(f"control {phase}:{arm}:{shape}: caught {cau} of {inj}")
                elif inj - exa > s.get("nonmodal_calls", 0):
                    errs.append(f"control {phase}:{arm}:{shape}: {inj - exa} inexact with "
                                f"{s.get('nonmodal_calls', 0)} disagreements")
                elif inj != exa:
                    notes.append(f"control {phase}:{arm}:{shape}: {inj - exa} inexact (allowed: disagreements present)")
                if s.get("golden_pass") is False:
                    errs.append(f"golden {phase}:{arm}:{shape}")
    for key, c in (d.get("cross") or {}).items():
        bad = [k for k in ("modal_equal", "inputs_equal") if c.get(k) is not True]
        if bad:
            errs.append(f"cross {key}: {','.join(bad)}")
        if c.get("ref_out_fnv_equal") is False:
            notes.append(f"cross {key}: reference outputs differ (reported only)")
    return errs, notes


def fi_cell(s: dict) -> list[int]:
    """[calls, disagreements, sentinel calls]; a cell with no injected control is excluded (all zero)."""
    if s.get("control_injected", 0) < 1:
        return [0, 0, 0]
    return [max(0, s.get("calls", 0) - s.get("control_injected", 0)), s.get("nonmodal_calls", 0),
            s.get("sentinel_calls", 0)]


def fi_pos_reproduced(main: dict) -> tuple[bool, dict]:
    detail, ok = {}, False
    for shape in POS_SHAPES:
        p_ = fi_cell(main.get("pos", {}).get(shape, {}))
        f_ = fi_cell(main.get("pos_fixed", {}).get(shape, {}))
        pv = fisher_one_sided(p_[1], p_[0], f_[1], f_[0])
        detail[shape] = {"pos": p_[:2], "pos_fixed": f_[:2], "fisher_p": pv}
        ok |= pv < 0.01
    return ok, detail


def score_flashinfer(paths: list[str], allow_dry: bool = False) -> dict:
    pooled = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])))   # uuid/arm/shape, main
    smoke_k = defaultdict(lambda: defaultdict(int))                                     # arm/shape, smoke
    jobs = []
    for p in paths:
        d = json.loads(pathlib.Path(p).read_text())
        errs, notes = fi_validity(d, allow_dry)
        summ = d.get("summary") or {}
        main, smoke = summ.get("main", {}), summ.get("smoke", {})
        repro, rdetail = fi_pos_reproduced(main)
        row = {"path": p, "uuid": uuid_of(d), "gpu": gpu_of(d).get("name"), "valid": not errs, "errors": errs,
               "notes": notes, "status": d.get("status"), "pos_reproduced": repro, "pos_detail": rdetail,
               "cells": {f"{a}:{s}": fi_cell(c) for a, sh in main.items() for s, c in sh.items()},
               "smoke": {f"{a}:{s}": c.get("nonmodal_calls", 0) for a, sh in smoke.items() for s, c in sh.items()}}
        if row["valid"]:
            for arm, shapes in main.items():
                for shape, s in shapes.items():
                    acc = pooled[row["uuid"]][arm][shape]
                    for i, v in enumerate(fi_cell(s)):
                        acc[i] += v
            for arm, shapes in smoke.items():
                for shape, s in shapes.items():
                    smoke_k[arm][shape] += fi_cell(s)[1]
        jobs.append(row)

    valid = [j for j in jobs if j["valid"]]
    uuids = sorted(pooled)
    verdicts = {}
    for shape in GENERAL:
        def tot(arm, i):
            return sum(pooled[u][arm][shape][i] for u in uuids)
        n_none, k_none, n_pat, k_pat = tot("none", 0), tot("none", 1), tot("patched", 0), tot("patched", 1)
        ks_none, ks_pat = smoke_k["none"][shape], smoke_k["patched"][shape]
        uuids_ge3 = [u for u in uuids if pooled[u]["none"][shape][1] >= 3]
        used = [u for u in uuids if pooled[u]["none"][shape][0] > 0]
        jobs_used = [j for j in valid if j["cells"].get(f"none:{shape}", [0])[0] > 0]
        pv = fisher_one_sided(k_none, n_none, k_pat, n_pat)
        patched_clean = k_pat == 0 and ks_pat == 0
        if n_none == 0:
            v = "not run"
        elif len(uuids_ge3) >= 2 and patched_clean and n_pat >= 0.9 * n_none and pv < 0.01:
            v = "positive (rule met)" if shape in CLEAN else "non-deterministic, cause not attributed"
        elif k_none == 0 and ks_none == 0:
            cal = bool(jobs_used) and all(j["pos_reproduced"] for j in jobs_used)
            v = f"null ({'calibrated' if cal else 'uncalibrated'}; {len(used)} UUID{'s' if len(used) != 1 else ''})"
        else:
            v = "mixed (no claim)"
        verdicts[shape] = {
            "class": "clean" if shape in CLEAN else "clustered", "verdict": v,
            "none": [n_none, k_none], "patched": [n_pat, k_pat], "smoke": {"none": ks_none, "patched": ks_pat},
            "fisher_p": pv, "bound_95_if_zero": zero_bound(n_none) if (k_none == 0 and ks_none == 0) else None,
            "uuids": used, "uuids_with_ge3": uuids_ge3, "patched_not_clean": not patched_clean,
            "per_uuid": {u: {"none": list(pooled[u]["none"][shape]), "patched": list(pooled[u]["patched"][shape])}
                         for u in uuids}}
    controls = {}
    for shape in PINNED:
        for arm in ("pos", "pos_fixed"):
            n = sum(pooled[u][arm][shape][0] for u in uuids)
            k = sum(pooled[u][arm][shape][1] for u in uuids)
            controls[f"{arm}:{shape}"] = {"calls": n, "disagreements": k, "cp95": cp_interval(k, n) if n else None,
                                          "upstream": UPSTREAM_POS[shape] if arm == "pos" else None}
    for shape in PINNED:
        c = controls[f"pos_fixed:{shape}"]
        c["not_clean"] = c["disagreements"] > 0
    # Gates read the LAST result file given as the job just finished (pass J2, then J3, in order).
    last = jobs[-1] if jobs else {"valid": False, "pos_reproduced": False}
    gates = {
        "J3": bool(last["valid"] and last["pos_reproduced"]),
        "J4": bool(last["valid"]) and any((v["none"][1] + v["smoke"]["none"]) >= 1 and not v["patched_not_clean"]
                                          for v in verdicts.values()),
    }
    return {"tool": "flashinfer", "jobs": jobs, "uuids": uuids, "general": verdicts, "pinned_controls": controls,
            "gates_for_next_jobs": gates}


def markdown_fi(r: dict) -> str:
    out = ["# P11 C4 (FlashInfer) score", "", "*Generated by `eval/p11_score.py`; do not edit by hand.*", "",
           "## Jobs", "", "| job | GPU | UUID | status | valid | positive control reproduced (b64 / b128 Fisher p) |",
           "|---|---|---|---|---|---|"]
    for j in r["jobs"]:
        ps = " / ".join(f"{j['pos_detail'][s]['fisher_p']:.2g}" for s in POS_SHAPES)
        out.append(f"| `{j['path']}` | {j['gpu']} | `{j['uuid']}` | {j['status']} | {j['valid']} | "
                   f"{j['pos_reproduced']} ({ps}) |")
    for j in r["jobs"]:
        if j["errors"] or j["notes"]:
            out += ["", f"`{j['path']}`:"] + [f"- error: {e}" for e in j["errors"]] + \
                   [f"- note: {n}" for n in j["notes"]]
    out += ["", "## Positive control (pinned family, main phase, pooled over valid jobs)", "",
            "| arm:shape | calls | disagreements | rate (95 % CP) | upstream B200 (#6138) |", "|---|---|---|---|---|"]
    for key, c in r["pinned_controls"].items():
        ci, up = c["cp95"], c["upstream"]
        rate = "-" if ci is None else f"{c['disagreements'] / max(1, c['calls']):.2e} ({ci[0]:.2e} – {ci[1]:.2e})"
        ups = "-" if up is None else f"{up[0]}/{up[1]} = {up[0] / up[1]:.2e}"
        out.append(f"| {key} | {c['calls']} | {c['disagreements']} | {rate} | {ups} |"
                   + (" **pos_fixed not clean**" if c.get("not_clean") else ""))
    out += ["", "## General family (the candidate)", "",
            "| shape | class | none: calls, disagreements (smoke) | patched: calls, disagreements (smoke) | Fisher p |"
            " 0-bound (95 %) | verdict |", "|---|---|---|---|---|---|---|"]
    for shape, v in r["general"].items():
        b = v["bound_95_if_zero"]
        out.append(f"| {shape} | {v['class']} | {v['none'][0]}, {v['none'][1]} ({v['smoke']['none']}) | "
                   f"{v['patched'][0]}, {v['patched'][1]} ({v['smoke']['patched']}) | {v['fisher_p']:.3g} | "
                   f"{'-' if b is None else f'{b:.2e}'} | {v['verdict']}"
                   f"{' (patched not clean)' if v['patched_not_clean'] else ''} |")
    g = r["gates_for_next_jobs"]
    out += ["", f"**Gates (from the last file given):** J3 (that job valid, positive control reproduced): {g['J3']}; "
                f"J4 (that job valid; a general shape with none >= 1 pooled and patched clean): {g['J4']}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- Hopper WAR (C3)

def score_hopper(paths: list[str], allow_dry: bool = False) -> dict:
    out = {"tool": "hopper", "jobs": []}
    for p in paths:
        d = json.loads(pathlib.Path(p).read_text())
        errs = []
        if d.get("job") != "p11_j1_hopper_war":
            errs.append(f"job {d.get('job')!r}")
        if d.get("dry") and not allow_dry:
            errs.append("dry run")
        if uuid_of(d) == "?" and not allow_dry:
            errs.append("no single GPU UUID")
        if not (d.get("bundle_check") or {}).get("ok"):
            errs.append("bundle check")
        if not d.get("smoke_ok") and not allow_dry:
            errs.append("smoke not ok")
        comps = d.get("components") or {}

        def data(name):
            c = comps.get(f"main:{name}") or {}
            return (c.get("data") or {}) if c.get("status") == "ok" else None

        job = {"path": p, "gpu": gpu_of(d).get("name"), "uuid": uuid_of(d), "errors": errs, "valid": not errs,
               "status": d.get("status"), "component_status": {k: v.get("status") for k, v in comps.items()}}
        # #3529 existence control
        i = data("i3529")
        if i is not None:
            arms = i.get("arms") or {}
            ctl = (i.get("controls") or {}).get("ok") is True
            n, f = arms.get("none", {}), arms.get("fenced", {})
            job["i3529"] = {"controls_ok": ctl,
                            "arms": {a: [v.get("bad_launches", 0), v.get("launches", 0), v.get("wrong_outputs", 0)]
                                     for a, v in arms.items()},
                            "reproduced": ctl and n.get("bad_launches", 0) >= 1 and f.get("launches", 0) >= 1
                            and f.get("bad_launches", 0) == 0}
        else:
            job["i3529"] = {"reproduced": None, "status": job["component_status"].get("main:i3529")}
        # litmus anchor
        lm = data("litmus_W")
        anchor = None
        if lm is not None:
            la = lm.get("arms") or {}
            anchor = (la.get("none", {}).get("weak_launches", 0) >= 1 and la.get("pf_r", {}).get("valid", 0) >= 1
                      and la.get("pf_r", {}).get("weak_launches", 0) == 0)
            job["litmus_W"] = {"arms": {a: [v.get("weak_launches", 0), v.get("valid", 0), v.get("launches", 0)]
                                        for a, v in la.items()}, "reproduced": anchor}
        else:
            job["litmus_W"] = {"reproduced": None, "status": job["component_status"].get("main:litmus_W")}
        # pilot: X proven per NLD
        pl = data("pilot")
        cfgs = (pl or {}).get("configs") or {}
        summ = {k: {"overlapped": v.get("overlapped"), "n": v.get("n"), "exit": v.get("exit")} for k, v in cfgs.items()}
        neg = summ.get(PILOT_NEG) or {}
        neg_ok = (neg.get("n") or 0) > 0 and neg.get("overlapped") == 0
        x_proven = {}
        for nld, name in PILOT_FOR_NLD.items():
            c = summ.get(name) or {}
            x_proven[nld] = bool(neg_ok and (c.get("n") or 0) > 0 and c.get("overlapped") == c.get("n"))
        job["pilot"] = None if pl is None else {
            "configs": summ, "negative_control_ok": neg_ok, "x_proven_by_nld": x_proven,
            "x_feasible_d64 (run.py)": (pl.get("verdict") or {}).get("x_feasible_d64")}
        # twin cells
        cells = {}
        for name in ("twin_tight_quiet", "twin_tight_W", "twin_rotary_quiet", "twin_rotary_W", "twin_rotary_X"):
            cond = name.rsplit("_", 1)[1]
            t = data(name)
            if t is None:
                cells[name] = {"verdict": "not run", "status": job["component_status"].get(f"main:{name}")}
                continue
            for nld, e in (t.get("nld") or {}).items():
                a_n, a_f = e["arms"].get("none", {}), e["arms"].get("fenced", {})
                ctl = (e.get("controls") or {}).get("ok") is True
                hpl = e.get("handoffs_per_launch") or 1
                kn, nn = a_n.get("bad_launches", 0), a_n.get("launches", 0)
                kf, nf = a_f.get("bad_launches", 0), a_f.get("launches", 0)
                clean = all(x.get(k, 0) == 0 for x in (a_n, a_f) for k in ("timeouts", "invalid_launches"))
                if cond == "X":
                    clean = clean and all(x.get("x_overlapped") == x.get("launches") for x in (a_n, a_f))
                pv = fisher_one_sided(kn, nn, kf, nf)
                if not ctl:
                    v = "controls failed (no claim)"
                elif a_n.get("other_regs", 0) > 0 or not clean or kf > 0:
                    v = "anomaly (no claim)"
                elif kn >= 3 and a_n.get("stale_regs", 0) >= 1 and nf >= 0.9 * nn and pv < 0.01:
                    v = "stale (rule met)"
                elif kn == 0 and nn > 0:
                    v = "null (anchored)" if (cond == "W" and anchor) else "null"
                else:
                    v = "mixed (no claim)"
                cells[f"{name}:nld{nld}"] = {
                    "verdict": v, "cond": cond, "nld": str(nld),
                    "none": [kn, nn, a_n.get("stale_regs", 0), a_n.get("other_regs", 0)], "fenced": [kf, nf],
                    "fisher_p": pv, "handoffs_per_launch": hpl,
                    "bound_95_per_launch": zero_bound(nn) if kn == 0 else None,
                    "bound_95_per_handoff_secondary": zero_bound(nn * hpl) if kn == 0 else None,
                    "x_overlapped": [a_n.get("x_overlapped"), a_f.get("x_overlapped")],
                    "inject": [(e.get("controls") or {}).get("inject_caught"),
                               (e.get("controls") or {}).get("inject_n")]}
        job["twin"] = cells
        g1 = False
        for k, v in cells.items():
            if not k.startswith("twin_rotary_") or v.get("verdict") != "stale (rule met)":
                continue
            if v["cond"] == "quiet" or (v["cond"] == "X" and job["pilot"] and x_proven.get(v["nld"], False)):
                g1 = True
        job["G1_met"] = bool(job["valid"] and g1)
        out["jobs"].append(job)
    return out


def markdown_hopper(r: dict) -> str:
    out = ["# P11 C3 (Hopper WAR, J1) score", "", "*Generated by `eval/p11_score.py`; do not edit by hand.*", ""]
    for j in r["jobs"]:
        out += [f"## `{j['path']}`", "", f"- GPU {j['gpu']}, UUID `{j['uuid']}`, valid {j['valid']}"
                f"{' (' + '; '.join(j['errors']) + ')' if j['errors'] else ''}, job status {j['status']}",
                f"- components: {j['component_status']}",
                f"- #3529 existence control: reproduced = {j['i3529'].get('reproduced')}; arms [bad, launches, wrong]"
                f" = {j['i3529'].get('arms')}",
                f"- litmus anchor (war, W): reproduced = {j['litmus_W'].get('reproduced')}; arms"
                f" [weak, valid, launches] = {j['litmus_W'].get('arms')}",
                f"- co-residency pilot: {j['pilot']}",
                f"- **G1 met: {j['G1_met']}**", "",
                "| cell | none [bad, launches, stale regs, other regs] | fenced [bad, launches] | Fisher p |"
                " 0-bound per launch (per hand-off, secondary) | verdict |", "|---|---|---|---|---|---|"]
        for k, v in j["twin"].items():
            if "none" not in v:
                out.append(f"| {k} | - | - | - | - | {v['verdict']} ({v.get('status')}) |")
                continue
            b = "-" if v["bound_95_per_launch"] is None else \
                f"{v['bound_95_per_launch']:.2e} ({v['bound_95_per_handoff_secondary']:.2e})"
            out.append(f"| {k} | {v['none']} | {v['fenced']} | {v['fisher_p']:.3g} | {b} | {v['verdict']} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["flashinfer", "hopper"])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--allow-dry", action="store_true", help="testing the scorer only; never for a claim")
    a = ap.parse_args()
    if a.tool == "flashinfer":
        r = score_flashinfer(a.results, a.allow_dry)
        md = markdown_fi(r)
    else:
        r = score_hopper(a.results, a.allow_dry)
        md = markdown_hopper(r)
    if a.md:
        pathlib.Path(a.md).write_text(md)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(r, indent=1))
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
