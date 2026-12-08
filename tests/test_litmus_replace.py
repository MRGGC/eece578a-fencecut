"""scripts/litmus_replace.py: test grouping, the reading each hand row is meant for, classes."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import litmus_replace as lr  # noqa: E402

needs_tl = pytest.mark.skipif(not lr.REGISTRY.exists() or not lr.oracle.PREDICTIONS.exists(),
                              reason="tma-litmus checkout not present")


@pytest.fixture(scope="module")
def tests():
    tables = {"predictions": lr.oracle.load_table(lr.oracle.PREDICTIONS),
              "p7": lr.oracle.load_table(lr.oracle.P7)}
    return lr.load_tests(tables)


@needs_tl
def test_grouping(tests):
    t, skipped = tests
    assert {"mpa", "war", "wga", "tca", "mpa_ca_mbar", "cld"} <= set(t)
    assert not set(t) & {"mpc", "srcr", "mpg", "neg_hoist"}
    mpa = {v.row: v for v in t["mpa"]}
    assert mpa["none"].row_class == "baseline" and not mpa["none"].hand
    assert {r for r, v in mpa.items() if v.hand} == {"pf_w", "pf_i", "pf_wi"}   # glob_i: no shared fence
    assert any(s.startswith("mpc") for s in skipped)


@needs_tl
def test_meant_for(tests):
    t, _ = tests
    m = {(v.family, v.row): v for vs in t.values() for v in vs}
    assert m[("mpa", "pf_w")].meant_for() == ["relaxed", "strict"]
    assert m[("mpa", "pf_i")].meant_for() == ["relaxed"]
    assert m[("mpa", "pf_wi")].meant_for() == ["relaxed", "strict", "defensive"]
    assert m[("war_lat", "pf_r")].meant_for() == ["relaxed", "strict"]          # via war/pf_r
    assert m[("mpa_ca_mbar", "mbar_cut_pf_i")].meant_for() == ["relaxed"]
    assert m[("mpa_ca", "pf_pre")].meant_for() == []
    assert m[("cld", "pf_i")].not_comparable()
    assert m[("war", "uni")].not_comparable().startswith("one-way")
    assert not m[("mpa", "pf_w")].not_comparable()


def test_classify_opt():
    base = {"removed": [], "added": [], "cost": 5, "shipped": 5}
    assert lr.classify_opt(base) == "same placement"
    assert lr.classify_opt(dict(base, removed=["x"], added=["y"])) == "equivalent"
    assert lr.classify_opt(dict(base, removed=["x"], cost=1)) == "cheaper"
    assert lr.classify_opt(dict(base, added=["y"], cost=9)) == "more expensive"
