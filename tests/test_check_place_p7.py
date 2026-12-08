"""scripts/check_place.py with P7 profiles (--profiles DIR): profiled relaxed/strict rows next to
the static ones, dyn_cost on every row, and the profiled gates (on Figure 2 with fabricated
profiles, and on hand-written rows)."""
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


cp = _load("check_place_p7", ROOT / "scripts/check_place.py")


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fig2_profiles(root, ks=(4, 64)):
    d = root / "synthetic" / "fig2_none.sm_90a"
    text = FIG2.read_text()
    graphs = graphs_of(parse(text))
    for k in ks:
        make_profile(d, graphs, fig2_counts(64, k, 64), shape=f"k{k}", tiles=64 * 64, text=text)
    return d


@needs_fig2
def test_gate_with_profiles_on_fig2(tmp_path, capsys):
    prof = tmp_path / "profiles"
    fig2_profiles(prof)
    out = tmp_path / "p.jsonl"
    args = ["--suites", "synthetic", "--files", "synthetic/fig2_none.sm_90a", "--out", str(out),
            "--operations", "repair", "--modes", "relaxed", "strict", "at-use",
            "--profiles", str(prof), "--train", "k4"]
    rc = cp.main(args)
    summary = json.loads((tmp_path / "p-summary.json").read_text())
    assert rc == 0, summary["gates"]
    rows = _rows(out)
    static = [r for r in rows if r.get("profile_id") is None]
    profiled = [r for r in rows if r.get("profile_id") is not None]
    assert {r["mode"] for r in static} == {"relaxed", "strict", "at-use"}
    assert {r["mode"] for r in profiled} == {"relaxed", "strict"}
    for r in rows:
        assert set(r["dyn_cost"]) == {"k4", "k64"}
        assert r["checks"]["diff"]["ok"] and r["checks"]["rerun"]["ok"]
    for r in profiled:
        assert r["train_shapes"] == ["k4"] and r["lower_bound"] is None
        assert r["dyn_cost"]["k4"]["raw"] == 20 * 64 and r["dyn_cost"]["k4"]["in_sample"]
    g = summary["gates"]
    assert g["profiled_lb_le_cost"]["checked"] == 2 and g["profiled_le_static"]["checked"] == 2
    assert g["profiled_relaxed_le_at_use"]["checked"] == 1
    assert "relaxed@profile" in summary["counts"]["synthetic"]["repair"]
    assert summary["gates"]["relaxed_le_at_use"]["checked"] == 1         # static rows only
    # --resume: nothing left
    assert cp.main(args + ["--resume"]) == 0
    assert len(_rows(out)) == len(rows)


def _row(**kw):
    base = {"file": "f.ptx", "suite": "synthetic", "arch": "sm_90a", "key": "synthetic/f.sm_90a",
            "entry": "k", "operation": "repair", "mode": "relaxed", "added": ["x"], "kept": [],
            "removed": [], "pinned": {}, "split": [], "cost": 10, "shipped": 0, "fences": 1,
            "guarded": 0, "lower_bound": 10, "exact": True, "candidate": "single", "residue": [],
            "unfixable": [], "cluster_skipped": 0, "by_role": {}, "notes": [],
            "checks": {"diff": {"ok": True}, "identity": {"clean_input": False, "open_input": 1,
                                                          "identical": False, "file_identical": False},
                       "rerun": {"ok": True, "left": 0, "left_relaxed": 0, "worse": [],
                                 "verdict_before": {}, "verdict_after": {}}}}
    base.update(kw)
    return base


def _dyn(**raw):
    return {s: {"raw": v, "tiles": t, "total": v / t} for s, (v, t) in raw.items()}


def test_summarize_profiled_gates():
    static = _row(dyn_cost=_dyn(a=(100, 4), b=(60, 6)))
    good = _row(profile_id="p1", train_shapes=["a", "b"], lower_bound=None, exact=None,
                profiled_cost=5, profiled_lb=5, profiled_exact=True, cost=40,
                dyn_cost=_dyn(a=(20, 4), b=(90, 6)))      # U = 20*3 + 90*2 = 240 <= 100*3 + 60*2 = 420
    bad = _row(profile_id="p2", train_shapes=["a"], lower_bound=None, exact=None,
               profiled_cost=3, profiled_lb=7, profiled_exact=False, cost=40,
               dyn_cost=_dyn(a=(120, 4), b=(0, 6)))        # 120 > 100 in-sample; lb > cost
    au = _row(mode="at-use", lower_bound=None, exact=None, cost=30, dyn_cost=_dyn(a=(110, 4), b=(60, 6)))
    s = cp.summarize([static, good, bad, au], [])
    g = s["gates"]
    assert g["profiled_le_static"]["checked"] == 2 and g["profiled_le_static"]["violations"] == 1
    assert g["profiled_lb_le_cost"]["violations"] == 1
    assert g["profiled_relaxed_le_at_use"]["checked"] == 2
    assert g["profiled_relaxed_le_at_use"]["violations"] == 1      # bad: 120 > 110
    assert not s["ok"]
    # profiled rows are not static rows: relaxed_le_at_use and lb_le_cost read the static row only
    assert g["relaxed_le_at_use"]["checked"] == 1 and g["lb_le_cost"]["checked"] == 1
    assert cp.union_dyn(good, ["a", "b"]) == 240 and cp.union_dyn(good, ["c"]) is None
