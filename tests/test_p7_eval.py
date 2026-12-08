"""scripts/p7_place.py and eval/dynamic.py (P7 wave 3 drafts) on fabricated Figure 2 profiles."""
import importlib.util
import json
import pathlib

import pytest

from fencecut.ptx import parse
from p7fab import fig2_counts, make_profile
from test_repair import graphs_of

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
needs_fig2 = pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p7 = _load("p7_place", ROOT / "scripts/p7_place.py")
dyn = _load("p7_dynamic", ROOT / "eval/dynamic.py")
N, CTAS = 64, 64


def test_trainings_merge_identical_sets():
    t = dict((tuple(k), v) for k, v in p7.trainings(["a", "b"]))
    assert t[("a", "b")] == ["union"]
    assert t[("a",)] == ["single:a", "loo:b"] and t[("b",)] == ["single:b", "loo:a"]
    assert len(p7.trainings(["a", "b", "c"])) == 1 + 3 + 3
    assert p7.trainings(["a"]) == [(("a",), ["union", "single:a"])]


def test_spearman():
    assert dyn.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert dyn.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert dyn.spearman([1, 1, 2], [5, 5, 9]) == pytest.approx(1.0)
    assert dyn.spearman([1, 2], [1, 2]) is None and dyn.spearman([1, 1, 1], [1, 2, 3]) is None


@needs_fig2
def test_p7_place_and_dynamic_on_fabricated_figure2(tmp_path):
    prof = tmp_path / "profiles"
    d = prof / "synthetic" / "fig2_none.sm_90a"
    text = FIG2.read_text()
    graphs = graphs_of(parse(text))
    for k in (0, 4, 64):
        make_profile(d, graphs, fig2_counts(N, k, CTAS), shape=f"k{k}", tiles=CTAS * N, text=text,
                     args={"ctas": CTAS, "iterations": N, "rare": k})
    out = tmp_path / "profiled-place.jsonl"
    rc = p7.main(["--profiles", str(prof), "--files", "synthetic/fig2_none.sm_90a", "--out", str(out)])
    summary = json.loads((tmp_path / "profiled-place-summary.json").read_text())
    assert rc == 0, summary["gates"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["operation"] for r in rows} == {"shipped", "repair"}
    assert summary["kernels"][0]["populations"] == {"fig2": "findings"}
    labels = {lab for r in rows for lab in (r.get("train") or ())}
    assert {"union", "single:k0", "single:k4", "loo:k64"} <= labels
    assert summary["gates"]["profiled_le_static"]["checked"] > 0
    assert summary["gates"]["diff"]["violations"] == 0 and summary["gates"]["rerun"]["violations"] == 0

    md, js = tmp_path / "d.md", tmp_path / "d.json"
    assert dyn.main(["--rows", str(out), "--profiles", str(prof), "--out-md", str(md),
                     "--out-json", str(js), "--plots", str(tmp_path / "plots")]) == 0
    res = json.loads(js.read_text())
    kernel = "synthetic/fig2_none.sm_90a"
    main = res["main"][kernel]
    per_cta = {s: {c: (v * N if v is not None else None) for c, v in line.items()} for s, line in main.items()}
    # the plan's table, per CTA: in-sample profiled relaxed 4 + 4k (k <= 30), static 128 / 260, at-use 192
    assert per_cta["k4"]["profiled relaxed in"] == 20 and per_cta["k0"]["profiled strict in"] == 4
    assert per_cta["k64"]["profiled relaxed in"] == 128 and per_cta["k64"]["profiled strict in"] == 260
    assert per_cta["k4"]["static relaxed"] == 128 and per_cta["k4"]["static strict"] == 260
    assert per_cta["k4"]["at-use"] == 192 and per_cta["k4"]["shipped"] == 0
    # the trap: leave k64 out (trained on k0 + k4), test on k64
    assert per_cta["k64"]["profiled relaxed out"] == 260
    cf = res["sanity"][kernel]["k4"]["closed_forms"]
    assert cf["tma_load"]["ok"] and cf["tma_store"]["ok"] and cf["rare_store"]["ok"]
    assert cf["join_after_store"]["per_iteration_cta"] == 4
    assert res["change"][kernel]["relaxed"]["same_as_static"] is False
    # union-trained (k0 + k4 + k64: P 4*3 + 4*68 = 284 < 2*64*3 = 384): the rare-branch cut; the
    # static cut's regret is 128/20 at k4 and 128/260 at k64
    assert res["change"][kernel]["relaxed"]["regret"]["k4"] == pytest.approx(128 / 20)
    assert res["change"][kernel]["relaxed"]["regret"]["k64"] == pytest.approx(128 / 260)
    assert "relaxed union" in res["out_of_sample"][kernel]
    assert all(v["rho"] is None or -1 <= v["rho"] <= 1 for v in res["spearman"][kernel].values())
    text_md = md.read_text()
    assert "## 2. Dynamic fences per tile" in text_md and "fig2_none" in text_md
    assert (tmp_path / "plots" / "profiled-fig2-crossover.csv").exists()
    assert (tmp_path / "plots" / "profiled-plot-a.csv").exists()
