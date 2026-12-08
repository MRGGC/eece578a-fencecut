"""P9 analysis (eval/p9_timing.py, eval/p9_plots.py) on synthetic job dirs from eval/p9_synth.py, whose
planted truth is known (see p9_synth's docstring)."""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import random
import statistics
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import p9_plots  # noqa: E402
import p9_synth  # noqa: E402
import p9_timing as T  # noqa: E402

P6_COST = pathlib.Path(__file__).resolve().parents[4] / "CPSC_521/project/tma-litmus/scripts/p6_cost.py"


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("p9synth")
    truth = p9_synth.generate(root, rounds=110, seed=3)
    res = T.analyze(sorted((root / "jobs").iterdir()), root / "p9-variants.json", root / "prereg-config.json")
    return root, truth, res


def unit(res, job, case):
    return next(u for u in res["units"] if u["job"] == job and u["case"] == case)


def rep(res, model, case, pair):
    return res["replication"][f"{model}|{case}|{pair}"]


# --------------------------------------------------------------------------------------------- statistics

@pytest.mark.skipif(not P6_COST.exists(), reason="CPSC 521 p6_cost.py not present")
@pytest.mark.parametrize("alpha", [0.05, 0.01])
@pytest.mark.parametrize("n", [5, 9, 10, 37, 200])
def test_median_interval_matches_p6_cost(alpha, n):
    spec = importlib.util.spec_from_file_location("p6_cost_ref", P6_COST)
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref          # p6_cost defines dataclasses
    try:
        spec.loader.exec_module(ref)
    finally:
        del sys.modules[spec.name]
    ref.ALPHA = alpha
    rng = random.Random(n)
    xs = [rng.lognormvariate(0, 0.01) for _ in range(n)]
    assert T.median_interval(xs, alpha) == ref.median_interval(xs)


def test_median_interval_known_order_statistics():
    xs = list(range(1, 201))
    lo, hi = T.median_interval(xs, 0.01)
    # P(Bin(200, 1/2) <= j-1) <= 0.005: j = 82, so [x_(82), x_(119)]
    assert (lo, hi) == (82, 119)
    assert T.median_interval([3.0, 1.0, 2.0], 0.01) == (1.0, 3.0)


def test_predict_tie_band_and_zeros():
    assert T.predict(32, 11, 1.25) == "+"
    assert T.predict(11, 32, 1.25) == "-"
    assert T.predict(4, 4, 1.25) == "tie"
    assert T.predict(5, 4, 1.25) == "+"          # exactly the band: directional
    assert T.predict(4.9, 4, 1.25) == "tie"
    assert T.predict(0, 4, 1.25) == "-"          # stripped has 0: directional
    assert T.predict(0, 0, 1.25) == "tie"
    assert T.predict(None, 4, 1.25) is None


def test_uuid_verdict_and_d5_claim():
    assert T.uuid_verdict(["-", "-"]) == "-"
    assert T.uuid_verdict(["-", "0"]) == "0"     # duplicated UUID: all its jobs must agree
    assert T.uuid_verdict(["+", "-"]) == "conflict"
    assert T.d5_claim({"u1": "-", "u2": "-", "u3": "0"}, 2) == "-"
    assert T.d5_claim({"u1": "-", "u2": "-", "u3": "+"}, 2) == "none"      # opposite sign on one
    assert T.d5_claim({"u1": "-", "u2": "conflict", "u3": "-"}, 2) == "none"
    assert T.d5_claim({"b1": "+", "b2": "0"}, 2) == "none"                 # B200: both UUIDs
    assert T.d5_claim({"b1": "+", "b2": "+"}, 2) == "+"


# ------------------------------------------------------------------------------------- synthetic truth

def test_truth_recovered(synth):
    _, truth, res = synth
    cover, n, worst = 0, 0, 0.0
    for u in res["units"]:
        t = truth["jobs"][u["job"]][u["case"]]["ratios"]
        for v, e in u["vs_baseline"].items():
            s = e["ratio"]
            n += 1
            cover += s["lo"] <= t[v] <= s["hi"]
            worst = max(worst, abs(s["median"] - t[v]))
    assert n > 300
    assert cover / n >= 0.95          # 99 % intervals; B200 quantization and drift included
    assert worst < 0.003


def test_primer_and_round0_dropped(synth):
    _, _, res = synth
    u = unit(res, "p9-synth-h1", "coop_c1/4096x4096x64/s1")
    assert u["rounds"] == 110
    assert u["dropped"]["primer"] == 111                      # one per round incl. round 0
    assert u["dropped"]["round0"] == len(u["variants"])
    # the slow primer (+8 %) and round 0 (+5 %) would show in the A/A ratio and the position effect
    assert abs(u["vs_baseline"]["aa"]["ratio"]["median"] - 1) < 0.002
    assert max(abs(x - 1) for x in u["position_effect"].values()) < 0.005


def test_delta_definition_and_layout_offset(synth):
    _, _, res = synth
    for u in res["units"]:
        devs = [max(abs(s["lo"] - 1), abs(s["hi"] - 1)) for c in ("aa", "cold1", "cold2", "cold4")
                if (s := (u["vs_baseline"].get(c) or {}).get("ratio"))]
        assert u["delta"] == max([0.003, *devs])
    ping = unit(res, "p9-synth-h1", "pingpong_c1/4096x4096x64/s1")
    assert ping["delta"] >= 0.007 and ping["delta"] == ping["delta_devs"]["cold2"]   # +0.7 % layout offset
    assert unit(res, "p9-synth-h1", "coop_c1/4096x4096x64/s1")["delta"] == 0.003
    assert not ping["too_noisy"]
    # pingpong rd (+0.8 %) is resolved on coop-like δ but not under the raised δ
    assert ping["vs_baseline"]["rd"]["verdict"] == "0"


def test_too_noisy_and_native(synth, tmp_path):
    root, _, res = synth
    assert all(u["native_outside_delta"] is False for u in res["units"] if u["native_outside_delta"] is not None)
    cfg = json.loads((root / "prereg-config.json").read_text())
    cfg["delta_ceiling"] = {"value": 0.005}
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    r2 = T.analyze(sorted((root / "jobs").iterdir()), root / "p9-variants.json", p)
    ping = unit(r2, "p9-synth-h2", "pingpong_c1/4096x4096x64/s1")
    assert ping["too_noisy"] and any("too noisy" in f for f in ping["flags"])
    r = rep(r2, "H100", "pingpong_c1/4096x4096x64/s1", "stripped/shipped")
    assert set(r["per_uuid"].values()) == {"noisy"} and r["claim"] == "none"


def test_d5_replication(synth):
    _, truth, res = synth
    dup, opp = truth["dup_uuid"], truth["opposite_uuid"]
    assert res["duplicate_uuids"] == {dup: ["p9-synth-h1", "p9-synth-h4"]}
    assert any("counted once" in n for n in res["notes"])
    # resolved on 3 UUIDs: claim
    r = rep(res, "H100", "coop_c1/4096x4096x64/s1", "oa/shipped")
    assert r["claim"] == "-" and len(r["per_uuid"]) == 3 and r["duplicate_uuids"] == [dup]
    # resolved only on the duplicated UUID (two jobs): counted once, no claim
    r = rep(res, "H100", "coop_c1/8192x4096x64/s1", "por/shipped")
    assert r["per_job"]["p9-synth-h1"]["verdict"] == "-" and r["per_job"]["p9-synth-h4"]["verdict"] == "-"
    assert r["per_uuid"][dup] == "-" and r["claim"] == "none"
    # opposite sign on one UUID: no claim
    r = rep(res, "H100", "pingpong_c1/4096x4096x64/s1", "oa/shipped")
    assert r["per_uuid"][opp] == "+"
    assert sum(v == "-" for v in r["per_uuid"].values()) == 2 and r["claim"] == "none"
    # B200: both UUIDs, through the 2 µs quantization
    assert rep(res, "B200", "sm100_1sm_c1/4096x4096x64/s1", "or/shipped")["claim"] == "+"


def test_check_failure_excluded(synth):
    _, _, res = synth
    assert "pingpong_c1|ou" in res["failed_checks"]
    assert any(n.startswith("D8: pingpong_c1 `ou`") for n in res["notes"])
    for u in res["units"]:
        if u["kernel"] == "pingpong_c1":
            assert "ou" not in u["vs_baseline"] and all("ou" not in k.split("/") for k in u["pairs"])
            assert u["excluded"] == {"ou": "failed exact check"}
            assert "stripped" in u["vs_baseline"]                # expect any: kept as the anchor
    rows = [r for r in res["k_table"] if r["variant"] == "ou"]
    assert rows and all(r["wording"] == "excluded (failed check)" and not r["per_uuid"] for r in rows)


def test_unclean_excluded(synth):
    _, _, res = synth
    assert all("osu" not in p["pair"].split("/") for p in res["scoring"]["pairs"])
    assert all("strict-unweighted" not in g["label"] for g in res["geomeans"] if g["set"] == "primary")
    rows = [r for r in res["k_table"] if r["variant"] == "osu"]
    assert rows and all(r["sass_class"] == "unclean" for r in rows)
    assert all(r["claim"] == "-" and r["wording"] == "faster, codegen changed (unclean; not attributed to fences)"
               for r in rows)
    # secondary geomean includes it, labelled
    sec = [g for g in res["geomeans"] if g["set"] == "incl. codegen-changed" and g["label"] == "optimize strict-unweighted"]
    assert sec and sec[0]["kernels"]["coop_c1"] < 0.98
    # `local` (por: stream false, class local) stays in the scoring and the primary geomean
    assert any("por" in p["pair"].split("/") for p in res["scoring"]["pairs"])
    assert any(g["set"] == "primary" and g["label"] == "optimize relaxed (profiled)" for g in res["geomeans"])
    assert T.Manifest({"kernels": [{"kernel": "k", "variants": [
        {"name": "x", "clean_sass": {"stream": False}}, {"name": "y", "clean_sass": {"stream": True}}]}]}
    ).sass_class("k", "x") == "unclean"


def test_wording(synth):
    _, _, res = synth
    w = {(r["case"], r["variant"]): r["wording"] for r in res["k_table"] if r["gpu_model"] == "H100"}
    assert w[("coop_c1/4096x4096x64/s1", "oa")] == "speedup (D5; instruction stream equal)"   # S1: class named
    assert w[("coop_c1/4096x4096x64/s1", "stripped")] == "anchor: faster (not a speedup)"
    # MF2: resolved only on the duplicated UUID: not a null
    assert w[("coop_c1/8192x4096x64/s1", "por")] == "resolved on 1 of 3 UUIDs, not replicated (no D5 claim)"
    assert w[("pingpong_c1/2048x2048x2048/s1", "or")] == "no resolved difference"
    cfg = res["config"]
    assert T.wording("placement", True, "clean", "none", "or", "shipped", cfg,
                     res_={"n": 1, "k": 1, "need": 2}) == "single-GPU, no D5 claims"
    assert T.wording("anchor", True, "clean", "none", "stripped", "shipped", cfg,
                     res_={"n": 3, "k": 1, "need": 2}) == "anchor: resolved on 1 of 3 UUIDs, not replicated (no D5 claim)"
    assert T.wording("placement", True, "local", "none", "rr", "shipped", cfg, fence_n=16, unit="cta",
                     res_={"n": 3, "k": 0, "need": 2}).startswith("not resolved against a δ")


def test_host_bound(synth):
    _, _, res = synth
    for u in res["units"]:
        assert u["host_bound"] == (u["kernel"] == "attn_fwd")
    u = unit(res, "p9-synth-h1", "attn_fwd/3x5x384/s1")
    assert u["host"]["host_bound_batches"] == u["host"]["batches"] and u["host"]["median_enqueue_frac"] > 0.9


def test_dose_slopes_recovered(synth):
    _, truth, res = synth
    a, b = truth["alpha_cycles"], truth["beta_cycles"]
    assert len(res["dose"]) == 8                               # 4 H100 jobs x 2 dose shapes
    for d in res["dose"]:
        cyc = {k: s["cycles_max_clock"]["median"] for k, s in d["slopes"].items()}
        assert cyc["combined|rounds"] == pytest.approx(a, rel=0.03)
        assert cyc["combined|count"] == pytest.approx(b, rel=0.06)
        assert cyc["b|rounds"] == pytest.approx(a + b, rel=0.03)                 # arm b: Δcount = Δrounds
        assert cyc["a|rounds"] == pytest.approx(a + 8 * b, rel=0.03)             # arm a: 8 warps per round
        ci = d["slopes"]["combined|rounds"]["cycles_max_clock"]
        assert ci["lo"] <= ci["median"] <= ci["hi"]
        comp = {c["name"]: c for c in d["comparisons"]}
        assert comp["side d=1 (b vs c)"]["verdict"] == "0"                     # b and c are the same truth
        assert comp["count-matched, side differs d=1"]["verdict"] == "-"                     # da1 faster than db8
        # the combined fit predicts the placements (additive truth), except por at 8192 (planted offset)
        for v, e in d["predictions"].items():
            if not (v == "por" and d["shape"] == "8192x4096x64"):
                assert e["pred_combined"]["median"] == pytest.approx(e["measured"]["median"], abs=0.03)


def test_geomean(synth):
    _, _, res = synth
    g = next(x for x in res["geomeans"] if x["gpu_model"] == "H100" and x["label"] == "optimize relaxed"
             and x["set"] == "primary")
    assert sorted(g["kernels"]) == ["coop_c1", "pingpong_c1"]          # attn_fwd is host-bound: left out (S6)
    assert g["group"] == "headline" and g["n_changed"] == 2 and g["n_identical"] == 0
    assert any("attn_fwd/3x5x384/s1 host-bound, left out" in n for n in res["notes"])
    for k, case in (("coop_c1", "coop_c1/4096x4096x64/s1"), ("pingpong_c1", "pingpong_c1/4096x4096x64/s1")):
        per_uuid = {}
        for u in res["units"]:
            if u["case"] == case and u["gpu_model"] == "H100":
                per_uuid.setdefault(u["uuid"], []).append(u["vs_baseline"]["or"]["ratio"]["median"])
        want = T.geomean([T.geomean(xs) for xs in per_uuid.values()])
        assert g["kernels"][k] == pytest.approx(want)
    assert g["geomean_ratio"] == pytest.approx(T.geomean(list(g["kernels"].values())))
    assert g["min_ratio"] == min(g["kernels"].values()) and g["max_ratio"] == max(g["kernels"].values())
    assert g["geomean_speedup"] == pytest.approx(1 / g["geomean_ratio"])
    rep_ = next(x for x in res["geomeans"] if x["gpu_model"] == "B200" and x["operation"] == "repair"
                and x["set"] == "primary")
    assert rep_["kernels"] and rep_["label"] == "repair relaxed"     # repair kept apart from optimize


def test_model_classes_hand_made():
    """4 placements (shipped, A, B, stripped) at one K = 64 shape and one large-K shape, with chosen claims."""
    man = T.Manifest({"kernels": [{"kernel": "k", "variants": [
        {"name": n, "role": "anchor" if n == "stripped" else "placement",
         "models": {s: {"count": c, "rounds": r, "static": st} for s in ("S64", "SBIG")}}
        for n, c, r, st in (("shipped", 32, 4, 100), ("A", 11, 4, 40), ("B", 18, 2, 90), ("stripped", 0, 0, 0))]}]})
    cfg = T.load_config(None)
    cfg["k64_shapes"] = {"k": ["S64"]}
    claims = {  # pair -> (claim, any unit resolved)
        ("S64", "A/shipped"): ("none", False),   # count: '-' -> unresolved; rounds: tie -> tie-consistent
        ("S64", "B/shipped"): ("-", True),       # count '-' concordant; rounds '-' concordant; static tie
        ("S64", "stripped/shipped"): ("-", True),
        ("S64", "A/B"): ("+", True),             # count '-' -> discordant; rounds '+' concordant
        ("S64", "A/stripped"): ("+", True),
        ("S64", "B/stripped"): ("+", True),
        ("SBIG", "A/shipped"): ("none", True),   # resolved on a unit, no D5 claim: rounds tie -> inconsistent
    }
    rep_ = {}
    for (shape, pair), (claim, anyr) in claims.items():
        i, j = pair.split("/")
        rep_[f"H100|k/{shape}|{pair}"] = {"gpu_model": "H100", "case": f"k/{shape}", "kernel": "k", "shape": shape,
                                          "pair": pair, "i": i, "j": j, "claim": claim, "per_uuid": {},
                                          "any_unit_resolved": anyr}
    scored = {("H100", f"k/{s}"): {"shipped", "A", "B", "stripped"} for s in ("S64", "SBIG")}
    out = T.score_models(rep_, man, cfg, scored)
    cls = {(p["shape"], p["pair"]): {m: p["models"][m]["class"] for m in ("count", "rounds", "static")}
           for p in out["pairs"]}
    assert cls[("S64", "A/shipped")] == {"count": "unresolved", "rounds": "tie-consistent", "static": "unresolved"}
    assert cls[("S64", "B/shipped")] == {"count": "concordant", "rounds": "concordant", "static": "tie violated"}
    assert cls[("S64", "A/B")] == {"count": "discordant", "rounds": "concordant", "static": "discordant"}
    assert cls[("SBIG", "A/shipped")]["rounds"] == "tie-inconsistent"
    h = {m: out["holds"][f"H100|k|{m}"] for m in ("count", "rounds", "static")}
    assert h["count"]["verdict"] == "fails" and h["count"]["discordant"] == 1
    # rounds: directional at S64 = B/shipped, stripped/shipped, A/B, A/stripped, B/stripped: all concordant
    assert h["rounds"]["verdict"] == "holds" and h["rounds"]["directional_k64"] == 5
    assert h["rounds"]["concordant_k64"] == 5
    assert h["static"]["verdict"] == "fails"
    # 'at least half concordant': with no discordant pair but too few concordant, the model fails
    for k in list(rep_):
        if rep_[k]["pair"] != "stripped/shipped":
            rep_[k]["claim"] = "none"
    out = T.score_models(rep_, man, cfg, scored)
    assert out["holds"]["H100|k|rounds"]["verdict"] == "fails"
    assert out["holds"]["H100|k|rounds"]["discordant"] == 0


# ------------------------------------------------------------------------------------- inputs and outputs

def test_env_and_smi_parsing(synth):
    root, _, res = synth
    j = next(x for x in res["jobs"] if x["job"] == "p9-synth-b1")
    assert j["gpu_model"] == "B200" and j["clock"]["max_sm_mhz"] == 1965 and j["clock"]["sm_count"] == 148
    assert 1800 < j["clock"]["sm_mean_mhz"] < 1966 and j["clock"]["throttle_masks"] == ["0x4"]
    assert T.parse_env({"gpus": [{"clock_max_sm_khz": 1980000}]})["max_sm_mhz"] == 1980
    u = unit(res, "p9-synth-h1", "coop_c1/4096x4096x64/s1")
    assert u["clock"]["smi_window"] == "job"     # the frozen case record has no absolute start time


def test_case_window_clock(synth):
    root, _, _ = synth
    job = T.load_job(root / "jobs" / "p9-synth-h1")
    t0 = job.smi[10]["t"]
    u = T.Unit(job, "c", "k", "sm_90a", "gemm", "s", 1, 1, job.uuid,
               case_rec={"start_utc": t0.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "elapsed_s": 2.0})
    c = T.unit_clock(u, {job.name: T.job_clock(job)})
    want = statistics.mean(r["sm"] for r in job.smi if t0 <= r["t"] <= t0 + (job.smi[14]["t"] - job.smi[10]["t"]))
    assert c["smi_window"] == "case" and c["smi_sm_mhz"] == pytest.approx(want)


def test_config_template_complete():
    raw = json.loads((ROOT / "results" / "p9-prereg-config.json").read_text())
    for k in T.DEFAULTS:
        assert k in raw, k
        assert raw[k]["comment"]
    cfg = T.load_config(ROOT / "results" / "p9-prereg-config.json")
    assert cfg["ci_level"] == 0.99 and cfg["delta_floor"] == 0.003 and cfg["delta_ceiling"] == 0.02
    assert cfg["tie_band"] == 1.25 and cfg["h100_min_uuids"] == 2 and cfg["b200_min_uuids"] == 2
    assert cfg["host_bound_frac"] == 0.8 and cfg["models"] == ["count", "rounds", "static"]


def test_cli_and_plots(synth, tmp_path, monkeypatch):
    root, _, _ = synth
    # p9_plots (frozen) defaults plot A's input to its pre-release name; it now lives under profiled-plots/
    draw_all = p9_plots.draw_all
    monkeypatch.setattr(p9_plots, "draw_all", lambda csv_dir, out_dir: draw_all(
        csv_dir, out_dir, ROOT / "results" / "profiled-plots" / "profiled-plot-a.csv"))
    out = tmp_path / "p9-timing"
    plots = tmp_path / "plots"
    assert T.main([*map(str, sorted((root / "jobs").iterdir())), "--manifest", str(root / "p9-variants.json"),
                   "--prereg-config", str(root / "prereg-config.json"), "--out", str(out),
                   "--plots-dir", str(plots), "--plots"]) == 0
    res = json.loads(out.with_suffix(".json").read_text())
    md = out.with_suffix(".md").read_text()
    assert res["schema"] == "p9-timing/1" and "## 5. Experiment R" in md
    for name in ("p9-plot-a.png", "p9-plot-b.png", "p9-plot-c.png", "p9-plot-a.csv", "p9-plot-b.csv",
                 "p9-plot-c.csv", "p9-k-table.csv"):
        assert (plots / name).stat().st_size > 0, name
    c_rows = p9_plots.read_csv(plots / "p9-plot-c.csv")
    assert {r["kind"] for r in c_rows} == {"dose", "placement", "anchor"}
    assert {r["arm"] for r in c_rows if r["kind"] == "dose"} == {"a", "b", "c"}
    pooled = p9_plots.pool(c_rows)
    assert pooled["shipped"]["dt"] == 0 and pooled["db32"]["dt"] > pooled["da4"]["dt"] > 0
    # every table row has as many cells as its header
    for block in md.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln.startswith("|")]
        if lines:
            assert len({ln.count("|") for ln in lines}) == 1, lines[0]


def test_no_manifest_still_runs(synth):
    root, _, _ = synth
    res = T.analyze([root / "jobs" / "p9-synth-h1" / "out"], None, None)
    assert any("no manifest" in n for n in res["notes"]) and res["units"]
    assert all(m["class"] == "no-prediction" for p in res["scoring"]["pairs"] for m in p["models"].values())
    assert math.isclose(res["config"]["tie_band"], 1.25)


def test_baseline_aliases_in_geomean(synth, tmp_path):
    """A placement merged into shipped (identical SASS, listed in shipped's aliases) counts as exactly 1."""
    root, _, _ = synth
    man = json.loads((root / "p9-variants.json").read_text())
    for k in man["kernels"]:
        if k["kernel"] == "coop_c1":
            next(v for v in k["variants"] if v["name"] == "shipped")["aliases"] = ["os"]
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    res = T.analyze(sorted((root / "jobs").iterdir()), p, root / "prereg-config.json")
    g = next(x for x in res["geomeans"] if x["gpu_model"] == "H100" and x["label"] == "optimize strict"
             and x["set"] == "primary")
    # M4: an identical kernel is counted and listed, never averaged in at 1.0
    assert g["kernels"] == {} and g["identical_to_baseline"] == ["coop_c1"]
    assert g["n_changed"] == 0 and g["n_identical"] == 1 and g["geomean_ratio"] is None


def test_per_kernel_baseline(synth, tmp_path):
    """A manifest kernel's own `baseline` (Figure 2: `none`) replaces the config's everywhere for that kernel."""
    root, _, _ = synth
    man = json.loads((root / "p9-variants.json").read_text())
    for k in man["kernels"]:
        if k["kernel"] == "attn_fwd":
            k["baseline"] = "or"
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    res = T.analyze(sorted((root / "jobs").iterdir()), p, root / "prereg-config.json")
    u = unit(res, "p9-synth-h1", "attn_fwd/3x5x384/s1")
    assert u["baseline"] == "or" and "or" not in u["vs_baseline"] and "shipped" in u["vs_baseline"]
    assert u["vs_baseline"]["shipped"]["ratio"]["median"] == pytest.approx(1 / 0.99, abs=0.003)
    assert "shipped/or" in u["pairs"] and all(k.endswith("/or") or "or" not in k.split("/") for k in u["pairs"])
    rows = {r["variant"]: r for r in res["k_table"] if r["case"] == "attn_fwd/3x5x384/s1"}
    assert rows["or"]["is_baseline"] and rows["or"]["wording"] == "baseline"
    # the synthetic controls are copies of shipped, so against `or` they sit 1 % off and widen δ
    assert u["delta"] > 0.009 and rows["shipped"]["wording"] == "host-bound (no claim)"     # attn_fwd: S6
    other = unit(res, "p9-synth-h1", "coop_c1/4096x4096x64/s1")
    assert other["baseline"] == "shipped"


def test_variant_missing_from_manifest_not_claimed(synth, tmp_path):
    root, _, _ = synth
    man = json.loads((root / "p9-variants.json").read_text())
    for k in man["kernels"]:
        if k["kernel"] == "coop_c1":
            k["variants"] = [v for v in k["variants"] if v["name"] != "oa"]
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    res = T.analyze(sorted((root / "jobs").iterdir()), p, root / "prereg-config.json")
    rows = [r for r in res["k_table"] if r["variant"] == "oa" and r["kernel"] == "coop_c1"]
    assert rows and all(r["sass_class"] == "unknown" and "no claim" in r["wording"] for r in rows
                        if r["claim"] != "none")
    assert all("oa" not in p["pair"].split("/") for p in res["scoring"]["pairs"] if p["kernel"] == "coop_c1")
    assert any("variant oa not in the manifest" in n for n in res["notes"])


# ------------------------------------------------------------------------- units, predictions, real data

PILOT = ROOT / "results/raw/runpod/318066b3-6d06-46ae-8779-b284a200ee16-u1"
REAL_MANIFEST = ROOT / "results/p9-variants.json"


def test_units_from_p7_profile():
    prof = "results/p7-profiles/triton/attn_fwd.sm_90a/h100.3x5x384.json"
    if not (ROOT / prof).exists():
        pytest.skip("P7 profile not present")
    tiles = json.loads((ROOT / prof).read_text())["tiles"]
    man = T.Manifest({"kernels": [{"kernel": "k", "unit": "cta", "variants": [
        {"name": "shipped", "models": {"3x5x384": {"count": 1, "profile": prof}, "9x9x9": {"profile": None}}}]}]})
    cfg = T.load_config(None)
    assert man.units("k", "3x5x384", cfg) == tiles and man.unit_name("k") == "cta"
    assert man.units("k", "9x9x9", cfg) is None                                   # no profile: per launch
    cfg["units_per_launch"] = {"k": {"3x5x384": 7}}
    assert man.units("k", "3x5x384", cfg) == 7                                     # config first
    assert man.units("coop_c1", "8192x8192x64", cfg) == 4096                       # GEMM closed form


def test_predictions_hand_made():
    man = T.Manifest({"kernels": [{"kernel": "k", "variants": [
        {"name": n, "role": r, "clean_sass": {"class": c},
         "models": {"S": {"count": cnt, "rounds": rd, "static": st, "rounds_producer1": rd}}}
        for n, r, c, cnt, rd, st in (("shipped", "placement", "clean", 32, 4, 100), ("A", "placement", "clean", 11, 4, 40),
                                     ("B", "placement", "local", 18, None, 95), ("C", "placement", "unclean", 1, 1, 1),
                                     ("stripped", "anchor", "clean", 0, 0, 0),
                                     ("da1", "dose", "clean", 64, 8, 0), ("db8", "dose", "clean", 64, 36, 0))]}]})
    cfg = T.load_config(None)
    cfg["k64_shapes"] = {"k": ["S"]}
    cfg["dose"] = {**cfg["dose"], "kernel": "k", "shapes": ["S"],
                   "comparisons": [{"name": "count-matched d=1", "pair": ["da1", "db8"]}]}
    pr = T.predictions(man, cfg)
    r = pr["rank"][0]
    assert r["variants"] == ["shipped", "A", "B", "stripped"] and r["left_out_placements"] == ["C"]
    pairs = {p["pair"]: p for p in r["pairs"]}
    assert set(pairs) == {"A/shipped", "B/shipped", "stripped/shipped", "A/B", "A/stripped", "B/stripped"}
    a = pairs["A/shipped"]["models"]
    assert a["count"]["predicted"] == "-" and a["rounds"]["predicted"] == "tie" and a["static"]["predicted"] == "-"
    assert pairs["A/shipped"]["discriminating"]
    assert pairs["B/shipped"]["models"]["rounds"]["predicted"] == "no prediction"
    assert pairs["B/shipped"]["models"]["static"]["predicted"] == "tie"
    assert pairs["B/shipped"]["discriminating"]              # count '-' vs static tie (rounds: none, ignored)
    assert not pairs["stripped/shipped"]["discriminating"]
    assert r["no_prediction"]["rounds"] == ["B"] and r["order_cheapest_first"]["count"][0] == "stripped"
    d = pr["dose"][0]["models"]
    assert d["count"]["dt_ratio"] == 1 and d["rounds"]["dt_ratio"] == pytest.approx(4 / 32)
    md = T.predictions_md(pr)
    for block in md.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln.startswith("|")]
        if lines:
            assert len({ln.count("|") for ln in lines}) == 1, lines[0]


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_predictions_real_manifest(tmp_path):
    out = tmp_path / "pred"
    assert T.main(["--predictions", "--out", str(out)]) == 0
    pr = json.loads(out.with_suffix(".json").read_text())
    coop = next(r for r in pr["rank"] if r.get("kernel") == "coop_c1" and r["shape"] == "4096x4096x64")
    assert coop["variants"][0] == "shipped" and "stripped" in coop["variants"]
    dm = next(d for d in pr["dose"] if d["pair"] == ["da1", "db8"] and d["shape"] == "4096x4096x64")["models"]
    assert dm["count"]["dt_ratio"] == pytest.approx(1) and dm["rounds"]["dt_ratio"] == pytest.approx(0.125)


def test_plots_dir_defaults_next_to_out(synth, tmp_path):
    root, _, _ = synth
    out = tmp_path / "sub" / "p9-timing"
    assert T.main([str(root / "jobs" / "p9-synth-b1"), "--manifest", str(root / "p9-variants.json"),
                   "--config", str(root / "prereg-config.json"), "--out", str(out)]) == 0
    assert (tmp_path / "sub" / "p9-plots" / "p9-k-table.csv").exists()


@pytest.mark.skipif(not PILOT.exists() or not REAL_MANIFEST.exists(), reason="pilot raw data not present")
def test_real_pilot_job():
    res = T.analyze([PILOT], REAL_MANIFEST, ROOT / "results" / "p9-prereg-config.json")
    assert res["jobs"][0]["gpu_model"] == "H100" and res["units"]
    for u in res["units"]:
        assert u["delta"] is not None and u["delta"] >= 0.003 and u["rounds"] >= 10
        assert u["units_per_launch"] and u["unit"] in ("tile", "cta", "cta-iteration")
        assert u["clock"]["smi_window"] == "case"
    fig2 = [u for u in res["units"] if u["kernel"] == "fig2.sm_90a"]
    assert fig2 and all(u["baseline"] == "none" and "none" not in u["vs_baseline"] for u in fig2)
    assert any("case record without batches" in n for n in res["notes"])           # the failed GEMM cases
    md = T.markdown(res)
    assert "## 3. Time table" in md


def test_experiment_f_scored_apart():
    """fig2 pairs are scored like R but get their own verdicts (f_holds), never R's."""
    man = T.Manifest({"kernels": [{"kernel": "fig2", "baseline": "none", "variants": [
        {"name": n, "role": r, "clean_sass": {"class": "clean"},
         "models": {s: {"count": c, "rounds": c, "static": st} for s in ("r0", "r4")}}
        for n, r, c, st in (("none", "anchor", 0, 0), ("prof", "placement", 4, 84), ("stat", "placement", 128, 44))]}]})
    cfg = T.load_config(None)
    cfg["f_scoring"] = {"kernel": "fig2", "shapes": ["r0", "r4"], "gpu_models": ["H100"]}
    claims = {"prof/none": "+", "stat/none": "+", "prof/stat": "-"}
    rep_ = {f"H100|fig2/{s}|{pair}": {"gpu_model": "H100", "case": f"fig2/{s}", "kernel": "fig2", "shape": s,
                                      "pair": pair, "i": pair.split("/")[0], "j": pair.split("/")[1], "claim": c,
                                      "per_uuid": {}, "any_unit_resolved": True}
            for s in ("r0", "r4") for pair, c in claims.items()}
    scored = {("H100", f"fig2/{s}"): {"none", "prof", "stat"} for s in ("r0", "r4")}
    out = T.score_models(rep_, man, cfg, scored)
    assert all(p["experiment"] == "F" for p in out["pairs"]) and len(out["pairs"]) == 6
    assert not any(h["kernel"] == "fig2" for h in out["holds"].values())
    assert out["f_holds"]["H100|fig2|count"]["verdict"] == "holds"
    assert out["f_holds"]["H100|fig2|static"]["verdict"] == "fails"          # static predicts prof slower
    md = "\n".join(T.scoring_md(out["f_holds"], out["pairs"], cfg, "x"))
    assert "fig2" in md and "**holds**" in md


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_predictions_include_f(tmp_path):
    out = tmp_path / "pred"
    assert T.main(["--predictions", "--out", str(out)]) == 0
    pr = json.loads(out.with_suffix(".json").read_text())
    f = [r for r in pr["rank"] if r["experiment"] == "F"]
    assert [r["shape"] for r in f] == ["it64_rare0", "it64_rare4", "it64_rare64"]
    assert all(r["baseline"] == "none" and r["variants"][0] == "none" for r in f)
    assert "## F: fig2.sm_90a it64_rare4" in out.with_suffix(".md").read_text()


F_TRUTH = {"por": {"it64_rare0": 0.98, "it64_rare4": 0.98, "it64_rare64": 1.0}, "rr": 1.01}


def _f_truth(v: str, shape: str) -> float:
    t = F_TRUTH.get(v, 1.0)
    return t[shape] if isinstance(t, dict) else t


def _write_fig2_jobs(root: pathlib.Path, rounds: int = 110) -> list[pathlib.Path]:
    """fig2.sm_90a cases in the README §3 format on 3 H100 UUIDs, baseline `none`, ratios F_TRUTH."""
    variants = ["none", "aa", "cold1", "cold2", "cold4", "rr", "rs", "ra", "por", "guide"]
    dirs = []
    for n in range(3):
        rng = random.Random(n)
        job, uuid = f"p9-synth-f{n}", f"GPU-f{n}f{n}f{n}f{n}-0000-0000-0000-00000000000{n}"
        out = root / job / "out"
        out.mkdir(parents=True)
        recs = []
        for shape in ("it64_rare0", "it64_rare4", "it64_rare64"):
            case = f"fig2.sm_90a/{shape}/s1"
            base = dict(job=job, case=case, harness="fig2", kernel="fig2.sm_90a", arch="sm_90a",
                        shape=[64, int(shape.split("rare")[1])], data_seed=1)
            for v in variants:
                recs.append({"rec": "check", "job": job, "case": case, "variant": v, "phase": "before",
                             "expect": "exact", "ok": True, "detail": {}, "gpu_uuid": uuid})
            for r in range(rounds + 1):
                g = 1 + 0.02 * math.sin(r / 5)
                order = variants[:]
                rng.shuffle(order)
                for pos, v in [(-1, order[0])] + list(enumerate(order)):
                    ms = 1.2 * _f_truth(v, shape) * g * math.exp(rng.gauss(0, 0.001)) * (1.1 if pos < 0 else 1)
                    recs.append({"rec": "batch", **base, "variant": v, "round": r, "pos": pos, "primer": pos < 0,
                                 "L": 50, "ms": ms, "enqueue_ms": 0.2 * ms, "gpu_uuid": uuid, "t_s": r * 0.02})
            recs.append({"rec": "case", **base, "L": 50, "rounds_done": rounds, "stopped_by": "rounds",
                         "elapsed_s": 1.0, "launch": {}, "variants": variants, "ok": True, "error": None,
                         "gpu_uuid": uuid})
        (out / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        (out / "env.json").write_text(json.dumps({"job": job, "start": {"gpus": [
            {"name": "NVIDIA H100 80GB HBM3", "uuid": uuid, "sm_count": 132, "clocks_max_sm_mhz": 1980}]}}))
        dirs.append(root / job)
    return dirs


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_experiment_f_end_to_end(tmp_path):
    """Synthetic fig2 records + the real manifest + the current config: F's D5 claims, pair classes and
    per-model verdicts follow from the planted ratios and the manifest's model costs."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    cfg = T.load_config(cfg_path)
    res = T.analyze(_write_fig2_jobs(tmp_path), REAL_MANIFEST, cfg_path)
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()), cfg["baseline"])
    fpairs = [p for p in res["scoring"]["pairs"] if p["experiment"] == "F"]
    shapes = cfg["f_scoring"]["shapes"]
    scored = T.predicted_variants(man, "fig2.sm_90a", cfg)
    assert scored[0] == "none" and {"rr", "por"} <= set(scored)
    assert len(fpairs) == len(shapes) * len(scored) * (len(scored) - 1) // 2
    assert not any(p["kernel"] == "fig2.sm_90a" for p in res["scoring"]["holds"].values())   # never in R
    for u in res["units"]:
        assert u["baseline"] == "none" and u["delta"] == 0.003
    expected_rows = []
    for p in fpairs:
        i, j = p["pair"].split("/")
        t = _f_truth(i, p["shape"]) / _f_truth(j, p["shape"])
        want = "+" if t > 1.003 else "-" if t < 1 / 1.003 else "none"
        assert p["claim"] == want, (p["shape"], p["pair"])
        assert set(p["per_uuid"].values()) == ({want} if want != "none" else {"0"})
        for m, x in p["models"].items():
            pred = T.predict(man.cost("fig2.sm_90a", p["shape"], i, m), man.cost("fig2.sm_90a", p["shape"], j, m),
                             cfg["tie_band"])
            assert x["class"] == T.classify(pred, want, want != "none"), (p["shape"], p["pair"], m)
            expected_rows.append((m, {"shape": p["shape"], "class": x["class"]}))
    # hand-checked cases: por is cheaper than shipped-like placements but costs more than `none` in every
    # model, while it is planted 2 % faster than `none` at rare0/rare4: discordant for every model
    by = {(p["shape"], p["pair"]): p["models"] for p in fpairs}
    for m in cfg["models"]:
        assert by[("it64_rare0", "por/none")][m]["class"] == "discordant"
        assert by[("it64_rare0", "rr/none")][m]["class"] == "concordant"
        assert by[("it64_rare64", "por/none")][m]["class"] == "unresolved"
    assert by[("it64_rare0", "rr/por")]["count"]["class"] == "concordant"      # count 2 vs 0.0625
    assert by[("it64_rare0", "rr/por")]["static"]["class"] == "discordant"     # static 20 vs 84
    fh = res["scoring"]["f_holds"]
    for m in cfg["models"] + cfg["sensitivity_models"]:
        want = T.model_holds([r for mm, r in expected_rows if mm == m], shapes, cfg["holds_min_concordant_frac"], "all")
        assert fh[f"H100|fig2.sm_90a|{m}"]["verdict"] == want["verdict"] == "fails"
        assert fh[f"H100|fig2.sm_90a|{m}"]["discordant"] >= 2
    md = T.markdown(res)
    assert "## 5F. Experiment F" in md and "fig2.sm_90a | count | **fails**" in md


# ------------------------------------------------------- Fable review fixes: M1, M4, M5, M6, S1, S2, S6, nits

def _write_kernel_jobs(root: pathlib.Path, kernel: str, shapes: list[str], variants: list[str], truth,
                       rounds: int = 110, n_jobs: int = 3, noise: float = 0.0008) -> list[pathlib.Path]:
    """`kernel` cases in the README §3 format on n_jobs H100 UUIDs; truth(v, shape) = time ÷ baseline time."""
    dirs = []
    for n in range(n_jobs):
        rng = random.Random(100 + n)
        job, uuid = f"p9-synth-{kernel}-{n}", f"GPU-{n}{n}{n}{n}abcd-0000-0000-0000-00000000000{n}"
        out = root / job / "out"
        out.mkdir(parents=True)
        recs = []
        for shape in shapes:
            case = f"{kernel}/{shape}/s1"
            base = dict(job=job, case=case, harness="gemm", kernel=kernel, arch="sm_90a",
                        shape=[int(x) for x in shape.split("x")], data_seed=1)
            for v in variants:
                recs.append({"rec": "check", "job": job, "case": case, "variant": v, "phase": "before",
                             "expect": "any" if v == "stripped" else "exact", "ok": True, "detail": {},
                             "gpu_uuid": uuid})
            for r in range(rounds + 1):
                g = 1 + 0.02 * math.sin(r / 5)
                order = variants[:]
                rng.shuffle(order)
                for pos, v in [(-1, order[0])] + list(enumerate(order)):
                    ms = 1.5 * truth(v, shape) * g * math.exp(rng.gauss(0, noise)) * (1.1 if pos < 0 else 1)
                    recs.append({"rec": "batch", **base, "variant": v, "round": r, "pos": pos, "primer": pos < 0,
                                 "L": 64, "ms": ms, "enqueue_ms": 0.2 * ms, "gpu_uuid": uuid, "t_s": r * 0.02})
            recs.append({"rec": "case", **base, "L": 64, "rounds_done": rounds, "stopped_by": "rounds",
                         "elapsed_s": 1.0, "launch": {}, "variants": variants, "ok": True, "error": None,
                         "gpu_uuid": uuid})
        (out / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        (out / "env.json").write_text(json.dumps({"job": job, "start": {"gpus": [
            {"name": "NVIDIA H100 80GB HBM3", "uuid": uuid, "sm_count": 132, "clocks_max_sm_mhz": 1980}]}}))
        dirs.append(root / job)
    return dirs


PING_K64 = ["4096x4096x64", "8192x4096x64", "8192x8192x64"]
PING_VARIANTS = ["shipped", "aa", "cold1", "cold2", "cold4", "rd", "or", "oa", "stripped"]


def _planted_world(model: str, man: "T.Manifest", f: float = 0.06):
    """'model exactly right': t_v / t_shipped = 1 - f + f c_v / c_shipped (controls are shipped copies)."""
    def truth(v: str, shape: str) -> float:
        if v in ("aa", "cold1", "cold2", "cold4"):
            return 1.0
        return 1 - f + f * man.cost("pingpong_c1", shape, v, model) / man.cost("pingpong_c1", shape, "shipped", model)
    return truth


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
@pytest.mark.parametrize("world", ["rounds", "count"])
def test_r_verdict_planted_worlds(tmp_path, world):
    """M1: on pingpong_c1 (real manifest and config), a world where rounds is exactly right and one where count
    is exactly right give different anchor-calibrated verdicts: the true model holds, the other fails."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    dirs = _write_kernel_jobs(tmp_path, "pingpong_c1", PING_K64, PING_VARIANTS, _planted_world(world, man))
    res = T.analyze(dirs, REAL_MANIFEST, cfg_path)
    v = next(x for x in res["verdicts"]["main"] if x["kernel"] == "pingpong_c1" and x["experiment"] == "R")
    other = "count" if world == "rounds" else "rounds"
    assert all(s["informative"] for s in v["shapes"].values())                 # stripped 6 % faster everywhere
    assert set(v["models"][world]["placements"]) == {"rd", "or", "oa"}
    assert v["models"][world]["verdict"] == "holds", v["models"][world]
    assert v["models"][other]["verdict"] == "fails"
    assert v["summary"] == f"{world} holds"
    # f recovered per UUID; rho of the true model contains the planted ratio
    for s in v["shapes"].values():
        for x in s["f"].values():
            assert x["f"]["lo"] <= 0.06 <= x["f"]["hi"] or abs(x["f"]["median"] - 0.06) < 0.002
    # S1: the clean-only sensitivity scores only `or` (rd, oa are local) and still separates the worlds
    sv = next(x for x in res["verdicts"]["sensitivity_classes"] if x["kernel"] == "pingpong_c1")
    assert set(sv["models"][world]["placements"]) == {"or"}
    assert sv["models"][world]["verdict"] == "holds" and sv["models"][other]["verdict"] == "fails"
    # ordinal (descriptive): in the rounds world `or` = shipped inside ±δ while count predicts −3.9 %
    pr = next(p for p in res["scoring"]["pairs"] if p["shape"] == PING_K64[0] and p["pair"] == "or/shipped")
    assert pr["models"]["count"]["null_vs_effect"] == (world == "rounds")
    assert not pr["models"]["rounds"]["null_vs_effect"]
    md = T.markdown(res)
    assert f"| H100 | pingpong_c1 | **summary** | **{world} holds** |" in md


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_r_verdict_uninformative_and_not_discriminated(tmp_path):
    """No anchor gap: every shape uninformative, so R on the kernel is uninformative. A small resolved gap
    (f = 0.45 %) with each placement planted midway between the two models' rho: both hold, 'not
    discriminated'."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    flat = _write_kernel_jobs(tmp_path / "flat", "pingpong_c1", PING_K64, PING_VARIANTS, lambda v, s: 1.0)
    v = next(x for x in T.analyze(flat, REAL_MANIFEST, cfg_path)["verdicts"]["main"] if x["kernel"] == "pingpong_c1")
    assert v["summary"] == "uninformative" and all(m["verdict"] == "uninformative" for m in v["models"].values())
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    f = 0.0045

    def mid(v, s):
        if v == "stripped":
            return 1 - f
        if v in ("rd", "or", "oa"):
            return statistics.mean(1 + f * (man.cost("pingpong_c1", s, v, m) / man.cost("pingpong_c1", s, "shipped", m)
                                            - 1) for m in ("count", "rounds"))
        return 1.0
    small = _write_kernel_jobs(tmp_path / "small", "pingpong_c1", PING_K64, PING_VARIANTS, mid)
    v = next(x for x in T.analyze(small, REAL_MANIFEST, cfg_path)["verdicts"]["main"] if x["kernel"] == "pingpong_c1")
    assert v["models"]["count"]["verdict"] == v["models"]["rounds"]["verdict"] == "not discriminated"
    assert v["summary"] == "not discriminated"


def test_rho_interval_from_f():
    f = {"median": 0.06, "lo": 0.05, "hi": 0.07}
    r = T.rho_interval(-0.5, f)
    assert r == pytest.approx({"median": 0.97, "lo": 0.965, "hi": 0.975})
    assert T.rho_coef(11, 32, "reference") == pytest.approx(11 / 32 - 1)
    assert T.rho_coef(3, 2, "anchor") == pytest.approx(1.5)
    assert T.rho_coef(3, 0, "anchor") is None and T.rho_coef(None, 2, "reference") is None


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_por_pos_alias_keeps_entry_operation():
    """M4: a por/pos alias takes its entry's operation (repair stays repair); on shipped, the kernel's."""
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    labs = dict((lab, op) for op, lab in man.labels("attn_fwd.sm_90a", "rr"))
    assert labs["repair relaxed (profiled)"] == "repair" and labs["repair strict (profiled)"] == "repair"
    assert "optimize relaxed (profiled)" not in labs
    assert ("repair", "repair relaxed (profiled)") in man.labels("sm100_2sm_c2", "shipped")   # rs/pos are repair
    assert ("optimize", "optimize strict (profiled)") in man.labels("coop_c1", "shipped")      # por is optimize
    assert man.labels("fig2.sm_90a", "por") == [("repair", "repair relaxed (profiled)"),
                                                 ("repair", "repair strict (profiled)")]


def test_dose_rho_recovered(synth):
    """M6: rho_dose = [Δt(da2) − Δt(da1)] ÷ [Δt(dc8) − Δt(dc1)] recovers the planted additive truth
    (α·4 + β·32) ÷ (α·28 + β·28) and gives 'per round' replicated at both dose shapes."""
    _, truth, res = synth
    a, b = truth["alpha_cycles"], truth["beta_cycles"]
    want = (4 * a + 32 * b) / (28 * a + 28 * b)
    assert 0.07 < want < 0.29
    for d in res["dose"]:
        r = d["rho"]["rho"]
        assert r["defined"] and r["rho"]["median"] == pytest.approx(want, abs=0.02)
        assert r["band"] == "per round"
        side = d["rho"]["rho_side"]["rho"]                       # arm b and c are the same truth: 1
        assert side["median"] == pytest.approx(1.0, abs=0.03)
    assert res["dose_verdict"]["H100"]["verdict"] == "per round"
    assert "**H100: per round**" in T.markdown(res)


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_dose_rho_predictions_real_manifest(tmp_path):
    out = tmp_path / "pred"
    assert T.main(["--predictions", "--out", str(out)]) == 0
    pr = json.loads(out.with_suffix(".json").read_text())
    for d in pr["dose_rho"]:
        assert d["models"]["count"]["rho"] == pytest.approx(32 / 28) and d["models"]["count"]["band"] == "per warp-execution"
        assert d["models"]["rounds"]["rho"] == pytest.approx(4 / 28) and d["models"]["rounds"]["band"] == "per round"
    shapes = [r["shape"] for r in pr["rank"] if r["kernel"] == "coop_c1"]
    assert shapes == PING_K64 + ["2048x2048x2048", "1024x2048x1024"]           # S3: all 5 shapes
    r = next(r for r in pr["rank"] if r["kernel"] == "coop_c1" and r["shape"] == PING_K64[0])
    assert r["calibrated"]["count"]["or"]["rho_at_prior_f"] == pytest.approx(1 - 0.06 * 21 / 32)
    assert r["calibrated"]["rounds"]["oa"]["k"] == pytest.approx(9 / 4 - 1)
    f = next(r for r in pr["rank"] if r["experiment"] == "F")
    assert f["frame"] == "anchor" and f["calibrated"]["count"]["ra"]["k"] == pytest.approx(3 / 2)


def test_marginal_layout_guard():
    """S2: a D5 claim is marginal unless >= need claiming UUIDs have |median − 1| >= 2δ on every job."""
    def job(u, med, v="-", d=0.003):
        return {"uuid": u, "verdict": v, "delta": d, "ratio": {"median": med, "lo": med - 0.001, "hi": med + 0.001}}
    pj = {"a": job("u1", 0.995), "b": job("u2", 0.995), "c": job("u3", 0.99)}
    assert T.marginal(pj, "-", 2, 2.0)                       # only u3 is beyond 2δ = 0.6 %
    pj["b"] = job("u2", 0.993)
    assert not T.marginal(pj, "-", 2, 2.0)
    assert not T.marginal(pj, "none", 2, 2.0)


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_delta_contains_fences_and_wording():
    """M5: fig2 and the TileLang/attention kernels' cold padding adds fences; the GEMMs' does not. A null on
    such a kernel is worded as not resolved against a δ that contains fences."""
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    cfg = T.load_config(ROOT / "results" / "p9-prereg-config.json")
    assert T.delta_fences(man, "fig2.sm_90a", "it64_rare0", cfg) == pytest.approx(0.25)
    assert T.delta_fences(man, "attn_fwd.sm_90a", "2x16x2048", cfg) == 16
    assert T.delta_fences(man, "coop_c1", "4096x4096x64", cfg) is None
    kernels = sorted({k for k in man.kernels for s in man.kernels[k]["shapes"] if T.delta_fences(man, k, s, cfg)})
    assert len(kernels) == 11
    w = T.wording("placement", True, "local", "none", "rr", "shipped", cfg, fence_n=16, unit="cta")
    assert w.startswith("not resolved against a δ that itself contains up to 16 fence executions per cta")
    assert T.wording("placement", True, "local", "-", "rr", "shipped", cfg, True, "host-influenced") == \
        "speedup (D5; local), marginal (may be layout); host-influenced"
    assert T.wording("placement", True, "clean", "-", "rr", "shipped", cfg, host="host-bound") == "host-bound (no claim)"


def test_failed_delta_control_flagged(synth, tmp_path):
    """Nit: a δ control that fails its output check leaves δ loudly (flag, header warning)."""
    root, _, _ = synth
    import shutil
    dirs = []
    for d in sorted((root / "jobs").iterdir()):
        shutil.copytree(d, tmp_path / d.name)
        dirs.append(tmp_path / d.name)
    rec = tmp_path / "p9-synth-h1" / "out" / "records.jsonl"
    rec.write_text(rec.read_text() + json.dumps({
        "rec": "check", "job": "p9-synth-h1", "case": "coop_c1/4096x4096x64/s1", "kernel": "coop_c1",
        "variant": "cold2", "phase": "after", "expect": "exact", "ok": False, "detail": {}}) + "\n")
    res = T.analyze(dirs, root / "p9-variants.json", root / "prereg-config.json")
    u = unit(res, "p9-synth-h1", "coop_c1/4096x4096x64/s1")
    assert u["delta_controls_failed"] == ["cold2"] and "cold2" not in u["delta_devs"]
    assert any("FAILED ITS OUTPUT CHECK" in f for f in u["flags"])
    md = T.markdown(res)
    assert "WARNING: a δ control failed its output check" in md
    assert "| p9-synth-h1 | H100 | NVIDIA H100 80GB HBM3 |" in md                # product name per job


# ------------------------------------------------- confirmation pass: MF1–MF4, SF1, SF3, duplicate-UUID nit

@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_r_verdict_anchor_layout_mf1(tmp_path):
    """MF1 (Fable's planted world): rounds exactly right, with layout offsets of the pilots' size on the
    cubins (stripped +0.45 %, rd +0.2 %, cold1 +0.45 %, cold2 −0.1 %, cold4 +0.1 %). Without widening f by ±δ
    the anchor's own layout offset makes rounds fail; with it, rounds holds."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    lay = {"stripped": 0.0045, "cold1": 0.0045, "cold2": -0.001, "cold4": 0.001, "rd": 0.002}
    world = _planted_world("rounds", man)
    dirs = _write_kernel_jobs(tmp_path, "pingpong_c1", PING_K64, PING_VARIANTS,
                              lambda v, s: world(v, s) * (1 + lay.get(v, 0.0)), rounds=200, noise=0.002)
    res = T.analyze(dirs, REAL_MANIFEST, cfg_path)
    v = next(x for x in res["verdicts"]["main"] if x["kernel"] == "pingpong_c1")
    assert v["models"]["rounds"]["verdict"] == "holds" and v["summary"] == "rounds holds"
    c = next(iter(res["calibration"].values()))
    assert c["f_widened"]["lo"] == pytest.approx(c["f"]["lo"] - c["delta"])
    assert c["f_widened"]["hi"] == pytest.approx(c["f"]["hi"] + c["delta"])


def test_sf1_marginal_inconsistency():
    """SF1: per job 'marginally inconsistent' when the inconsistency disappears at ±marginal_factor·δ; it counts
    as inconsistent, and a model failing only through those is 'fails, marginal (may be layout)'."""
    assert T._uuid_consistency(["marginally inconsistent", "marginally inconsistent"]) == "inconsistent"
    assert T._uuid_consistency(["marginally inconsistent", "consistent"], lenient=True) == "consistent"
    assert T._uuid_consistency(["inconsistent", "consistent"]) == "mixed"


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_sf1_fails_marginal(tmp_path):
    """rounds exact, but `or` planted 0.55 % off rounds' rho (δ = 0.3 %): beyond δ, within 2δ."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    man = T.Manifest(json.loads(REAL_MANIFEST.read_text()))
    world = _planted_world("rounds", man)
    dirs = _write_kernel_jobs(tmp_path, "pingpong_c1", PING_K64, PING_VARIANTS,
                              lambda v, s: world(v, s) * (1.0055 if v == "or" else 1.0))
    v = next(x for x in T.analyze(dirs, REAL_MANIFEST, cfg_path)["verdicts"]["main"] if x["kernel"] == "pingpong_c1")
    assert v["models"]["rounds"]["verdict"] == "fails, marginal (may be layout)"
    assert v["models"]["count"]["verdict"] == "fails"


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="no manifest")
def test_sf3_clean_only_no_placement_is_no_data(tmp_path):
    """fig2 has no clean placement: the clean-only sensitivity verdict says 'no data'."""
    cfg_path = ROOT / "results" / "p9-prereg-config.json"
    res = T.analyze(_write_fig2_jobs(tmp_path), REAL_MANIFEST, cfg_path)
    sv = next(x for x in res["verdicts"]["sensitivity_classes"] if x["experiment"] == "F")
    assert sv["summary"] == "no data" and all(m["verdict"] == "no data" for m in sv["models"].values())
    mv = next(x for x in res["verdicts"]["main"] if x["experiment"] == "F")
    assert mv["summary"] != "no data"


def test_mf3_dose_undefined_is_neither():
    cfg = T.load_config(None)
    den = {"median": -1.0, "lo": -3.0, "hi": 1.0}
    def unit_(job, uuid, shape, defined=False, missing=False):
        r = {"rho": None if missing else {"median": 0.1, "lo": 0.0, "hi": 0.2}, "defined": defined,
             "band": "per round" if defined else None, "missing": missing,
             "denominator_ns": None if missing else den}
        return {"gpu_model": "H100", "job": job, "uuid": uuid, "shape": shape, "too_noisy": False, "rho": {"rho": r}}
    shapes = cfg["dose"]["shapes"]
    und = [unit_(f"j{i}", f"u{i}", s) for i in range(3) for s in shapes]
    v = T.dose_verdict(und, cfg)["H100"]
    assert v["verdict"] == "neither" and v["reason"].startswith("ρ_dose undefined: Δt(dc8) − Δt(dc1) not above 0")
    assert "[-3, 1] ns/unit" in v["reason"]
    miss = [unit_(f"j{i}", f"u{i}", s, missing=True) for i in range(3) for s in shapes]
    assert T.dose_verdict(miss, cfg)["H100"]["verdict"] == "no data"
    # a UUID with one too-noisy job and one banded job is mixed
    ok = [unit_(f"j{i}", f"u{i}", s, defined=True) for i in range(3) for s in shapes]
    noisy = dict(unit_("j9", "u0", shapes[0], defined=True), too_noisy=True)
    v = T.dose_verdict(ok + [noisy], cfg)["H100"]
    assert v["shapes"][shapes[0]]["per_uuid"]["u0"] == "mixed" and v["verdict"] == "per round"


def test_mf4_host_bound_case_leaves_geomeans_entirely(synth):
    """Only one H100 job of a case host-bound: every job of that case leaves the geomeans, one note."""
    _, _, res = synth
    stats = json.loads(json.dumps(res["units"]))
    case = "pingpong_c1/4096x4096x64/s1"
    for st in stats:
        st["host_bound"] = st["case"] == case and st["job"] == "p9-synth-h1"
    man = T.Manifest(json.loads((synth[0] / "p9-variants.json").read_text()))
    notes = []
    gs = T.geomeans(stats, man, res["config"], res["failed_checks"], notes)
    assert all("pingpong_c1" not in g["kernels"] and "pingpong_c1" not in g["identical_to_baseline"] for g in gs)
    assert sum(case in n and "host-bound" in n for n in notes) == 1


def test_duplicate_uuid_note_only_when_jobs_share_a_case(tmp_path):
    """Two jobs on one GPU with disjoint cases (main-G and main-T) are not 'counted once'."""
    a = _write_kernel_jobs(tmp_path / "a", "pingpong_c1", PING_K64[:1], ["shipped", "aa", "or"], lambda v, s: 1.0,
                           n_jobs=1)
    b = _write_kernel_jobs(tmp_path / "b", "coop_c1", PING_K64[:1], ["shipped", "aa", "or"], lambda v, s: 1.0,
                           n_jobs=1)
    res = T.analyze(a + b, None, None)
    assert res["duplicate_uuids"] == {} and len(res["same_gpu_jobs"]) == 1
    assert not any("counted once" in n for n in res["notes"])
