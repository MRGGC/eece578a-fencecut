#!/usr/bin/env python3
"""P7 round 2 report (`results/p7-prereg.md`, Round 2): bit-exact runs of every new output and the
measured = predicted fence counts -> results/p7-hw.{md,json}.

    .venv/bin/python eval/p7_r2_report.py results/raw/runpod/<h100 job>.json results/raw/runpod/<b200 job>.json

Reads the raw Runpod job files (the durable record) and, for measured = predicted, re-runs
eval/p7_measured.py on the at-fences profiles they contain (written to results/p7-atf/ first).
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import p7_measured  # noqa: E402

AT_FENCES = {  # (key, at-fences build, placed output sha prefix) per GPU, as in results/p7-prereg.md Deviation 4
    "h100": [("synthetic/fig2_none.sm_90a", "atf_prof", "b51100502ad3"),
             ("synthetic/fig2_none.sm_90a", "atf_rr_static", "a354058b1d0f"),
             ("cutlass/gemm_sm90_coop_c1.sm_90a", "atf_rr_prof", "10f57049c092"),
             ("cutlass/gemm_sm90_coop_c1.sm_90a", "atf_rr_static", "371a16e7687f")],
    "b200": [("synthetic/fig2_none.sm_100a", "atf_prof_cde3", "86722dff7210"),
             ("synthetic/fig2_none.sm_100a", "atf_prof_a90e", "58a62dae7d01"),
             ("synthetic/fig2_none.sm_100a", "atf_rr_static", "b11a8f0024ad")],
}


def files_of(raw_path: pathlib.Path) -> tuple[str, dict, dict]:
    raw = json.loads(raw_path.read_text())
    out = raw["status"]["output"]
    return raw["submission"]["gpu"], {k: v["text"] for k, v in out["files"].items()}, raw


def fig2(part: dict) -> list[dict]:
    rows = collections.OrderedDict()
    for c in part["cases"]:
        r = rows.setdefault((c["kind"], c["label"]), {"kind": c["kind"], "label": c["label"], "shapes": 0,
                                                       "ok": True, "wrong_words": 0, "varying": 0})
        r["shapes"] += 1
        r["ok"] &= bool(c["ok"])
        r["wrong_words"] += sum(c.get("wrong_words") or [0])
        r["varying"] += len(c.get("varying") or [])
    return list(rows.values())


def gemm(part: dict) -> list[dict]:
    rows = collections.OrderedDict()
    for c in part["cases"]:
        r = rows.setdefault((c["kernel"], c["variant"]), {"kernel": c["kernel"], "variant": c["variant"],
                                                         "kind": c.get("kind") or "bitexact", "runs": 0, "ok": True})
        r["runs"] += 1
        r["ok"] &= bool(c.get("exact_ok") and c.get("bitwise_equal_original"))
    return list(rows.values())


def triton(part: dict) -> list[dict]:
    variants = {}
    for k, v in part["kernels"].items():
        for name, meta in v["variants"].items():
            if name in ("original", "profile"):
                continue
            variants[(k, name)] = {"kernel": k, "variant": name, "sha256": (meta or {}).get("sha256"),
                                   "in_candidates": not name.startswith("x"),   # D's extras are named x… (in_candidates: false)
                                   "fence_view_async": (meta or {}).get("fence_view_async"),
                                   "launches": 0, "bitwise_equal": True, "errors": 0}
    for c in part.get("cases", []):
        r = variants.get((c["kernel"], c["variant"]))
        if r is None:
            continue
        r["launches"] += c.get("launches") or 0
        n = c.get("launches") or 0
        # bitwise_equal is the number of launches equal to the original: all of them must be
        r["bitwise_equal"] &= n > 0 and c.get("bitwise_equal") == n and not c.get("mismatches")
        r["errors"] += len(c.get("errors") or [])
    originals_ok = {k: bool(v.get("ok")) for k, v in part["kernels"].items()}
    return [dict(r, kernel_ok=originals_ok[r["kernel"]]) for r in variants.values()]


def main(argv=None) -> int:
    paths = [pathlib.Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    report = {"jobs": {}, "fig2": {}, "gemm": {}, "triton": {}, "measured": []}
    for path in paths:
        gpu, files, raw = files_of(path)
        report["jobs"][gpu] = {"job": raw["submission"]["job_id"], "seconds": raw["status"]["output"]["duration_s"],
                               "gpu_uuid": json.loads(files["env.json"]).get("gpu_uuid")}
        for name, text in files.items():
            parts = pathlib.PurePosixPath(name).parts
            if parts[0] in ("p7-profiles", "p7_profiles"):
                q = ROOT / "results/p7-atf" / pathlib.PurePosixPath(*parts[1:])
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text(text)
        report["fig2"][gpu] = fig2(json.loads(files[f"fig2_r2_{gpu}.json"]))
        report["gemm"][gpu] = gemm(json.loads(files[f"gemm_r2_{gpu}.json"]))
        report["triton"][gpu] = triton(json.loads(files["triton_r2.json"]))
        cands = json.loads((ROOT / "results/profiled-candidates.json").read_text())
        for key, atf, prefix in AT_FENCES[gpu]:
            x = next(x for x in cands[key] if x["sha256"].startswith(prefix))
            suite, name = key.split("/")
            case = {"key": key, "label": x["labels"][0], "sha256": x["sha256"],
                    "map": str(ROOT / f"results/p7-atf/{suite}/{name}.{atf}/MAP.json"),
                    "profiles": sorted(str(p) for p in (ROOT / f"results/p7-atf/{suite}/{name}.{atf}").glob(f"{gpu}.*.json") if p.name != "MAP.json")}
            r = p7_measured.compare(case)
            r["gpu"], r["build"] = gpu, atf
            report["measured"].append(r)
    report["ok"] = (all(r["ok"] for v in report["fig2"].values() for r in v)
                    and all(r["ok"] for v in report["gemm"].values() for r in v)
                    and all(r["bitwise_equal"] and not r["errors"] and r["launches"] > 0 and r["kernel_ok"]
                            for v in report["triton"].values() for r in v)
                    and all(r["ok"] for r in report["measured"]))
    (ROOT / "results/profiled-hw.json").write_text(json.dumps(report, indent=1) + "\n")

    md = ["# Profiled placements on hardware",
          "",
          "*Generated by `eval/p7_r2_report.py` from the raw Runpod job files. Rules: `results/p7-prereg.md` "
          "(Round 2, Deviation 4). One H100 and one B200 (B200 provisional).*",
          "", f"**All checks pass: {report['ok']}.** Jobs: " +
          ", ".join(f"{g} `{j['job']}` ({j['seconds']:.0f} s)" for g, j in report["jobs"].items()), "",
          "## Figure 2 (exact output check, every round-1 shape)", "",
          "| GPU | kind | label | shapes | ok | wrong words |", "|---|---|---|---|---|---|"]
    for g, rows in report["fig2"].items():
        md += [f"| {g} | {r['kind']} | {r['label']} | {r['shapes']} | {r['ok']} | {r['wrong_words']} |" for r in rows]
    md += ["", "## GEMMs (exact reference and d_hash = original, the production-kernel protocol)", "",
           "| GPU | kernel | variant | kind | runs | ok |", "|---|---|---|---|---|---|"]
    for g, rows in report["gemm"].items():
        md += [f"| {g} | {r['kernel']} | {r['variant']} | {r['kind']} | {r['runs']} | {r['ok']} |" for r in rows]
    md += ["", "## Triton (bitwise equal to Triton's original; 3 shapes × 3 seeds × 3 rounds)", "",
           "| GPU | kernel | variant | pre-registered | SASS fences | launches | bitwise equal |", "|---|---|---|---|---|---|---|"]
    for g, rows in report["triton"].items():
        md += [f"| {g} | {r['kernel']} | {r['variant']} | {r['in_candidates']} | {r['fence_view_async']} | "
               f"{r['launches']} | {r['bitwise_equal'] and not r['errors']} |" for r in rows]
    md += ["", "## Measured = predicted (one counter before each proxy fence of a placed output)", "",
           "| GPU | kernel | placement | shapes | fences | measured = predicted, per fence |", "|---|---|---|---|---|---|"]
    for r in report["measured"]:
        nf = {v.get("fences") for v in r["shapes"].values()}
        md.append(f"| {r['gpu']} | {r['key']} | {r['label']} (output {r['sha256'][:12]}; one of its training labels) | {len(r['shapes'])} | {'/'.join(map(str, sorted(nf)))} | {r['ok']} |")
    (ROOT / "results/profiled-hw.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:6]))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
