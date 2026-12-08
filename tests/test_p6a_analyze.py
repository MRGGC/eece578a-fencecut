"""eval/p6a_analyze.py: scoring equal to tma-litmus scripts/analyze.py, and the prereg verdicts."""
import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import p6a_analyze as pa  # noqa: E402

RAW = pa.TL / "results" / "raw" / "2026-11-27"
FILES = [RAW / "h100" / "181500_d1893b7c-38f9-4bb4-b423-001daf8f1d91-u1.results.jsonl",   # corw C, war W (confirm B2)
         RAW / "h100" / "181410_d4d300ab-a7f5-4bfe-9f0b-798faff3073d-u1.results.jsonl",   # cowr (confirm A)
         RAW / "h100" / "181644_e5896c62-29ee-4fb8-be39-45fdfb32b450-u1.results.jsonl",   # mpa L (E2)
         RAW / "b200" / "184924_b4486296-96c0-45be-9018-6154cf6672b2-u2.results.jsonl"]   # mpa L (E2) on B200

# tma-litmus scripts/analyze.py --csv on FILES (2026-12-05): (model, uuid, family, settings, arm, launches,
# weak launches, weak vecs, at-risk weak vecs, weak rows as printed). All 162 groups of that run agreed.
EXPECTED = [
    ('B200', '2ab4adcc', 'mpa', 'f7ac6707', 'none', 25, 25, 106366008, 106349828, '~3422805 (scan 370033/409600)'),
    ('B200', '2ab4adcc', 'mpa', 'f7ac6707', 'ctl_no_copy', 25, 0, 0, 0, '0'),
    ('B200', '2ab4adcc', 'mpa', 'f7ac6707', 'ctl_wrong_stage', 25, 25, 968030262, 121004800, '~3781400 (scan 408800/409600)'),
    ('B200', '2ab4adcc', 'mpa', 'f7ac6707', 'pf_i', 100, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '70020c64', 'corw', '3d4d3053', 'none', 25, 25, 49642785, 12765832, '12765832'),
    ('H100 80GB HBM3', '70020c64', 'corw', '3d4d3053', 'ctl_load_first', 25, 25, 54067200, 13516800, '13516800'),
    ('H100 80GB HBM3', '70020c64', 'corw', '3d4d3053', 'pf_cta', 100, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '10bbb29a', 'cowr', '661ee41e', 'none', 25, 25, 2647706, 2647706, '2647706'),
    ('H100 80GB HBM3', '10bbb29a', 'cowr', '661ee41e', 'ctl_no_copy', 25, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '10bbb29a', 'cowr', '6ca74503', 'pf_cta', 100, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '10bbb29a', 'cowr_lat', 'e11630ca', 'none', 10, 10, 271553, 271553, '271553'),
    ('H100 80GB HBM3', '64a04dd0', 'mpa', 'f7ac6707', 'none', 25, 25, 97501920, 97423736, '~3116240 (scan 377726/409600)'),
    ('H100 80GB HBM3', '64a04dd0', 'mpa', 'f7ac6707', 'ctl_wrong_stage', 25, 25, 863382750, 107923200, '~3372600 (scan 408800/409600)'),
    ('H100 80GB HBM3', '64a04dd0', 'mpa', 'f7ac6707', 'pf_i', 100, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '70020c64', 'war', 'bb411ea3', 'none', 25, 25, 1661069704, 429484946, '~13452285 (scan 815290/819200)'),
    ('H100 80GB HBM3', '70020c64', 'war', 'bb411ea3', 'bar_handoff', 25, 25, 1678013182, 430488026, '~13477860 (scan 816840/819200)'),
    ('H100 80GB HBM3', '70020c64', 'war', 'bb411ea3', 'pf_r', 100, 0, 0, 0, '0'),
    ('H100 80GB HBM3', '70020c64', 'war', 'bb411ea3', 'acqrel_p', 25, 25, 17389889, 15362151, '~989901 (scan 59994/819200)'),
    ('H100 80GB HBM3', '70020c64', 'war_lat', 'bb411ea3', 'acqrel_p', 10, 10, 2844347, 2562990, '~144342 (scan 2187/81920)'),
]


def rows_text(j):
    if j["weak_rows"] is None:
        return "n/a"
    if j["rows_estimated"]:
        return f"~{j['weak_rows']:.0f} (scan {j['row_sample'][0]}/{j['row_sample'][1]})"
    return str(round(j["weak_rows"]))


@pytest.mark.skipif(not all(f.exists() for f in FILES), reason="tma-litmus raw results not present")
def test_reproduces_tma_litmus_analyze():
    res = pa.Results()
    for f in FILES:
        res.load(f)
    got = {}
    for g in res.groups.values():
        j = g.to_json()
        got[(j["model"].removeprefix("NVIDIA "), j["uuid"].removeprefix("GPU-")[:8], j["family"], j["settings"],
             j["arm"])] = (j["launches"], j["weak_launches"], j["weak_vecs"], j["risk_weak_vecs"], rows_text(j))
    assert len(got) == 162
    for e in EXPECTED:
        assert got[e[:5]] == e[5:], e


def test_layout_scoring_matches_tma_litmus():
    lay = pa.TL / "runner" / "layouts"
    if not lay.exists():
        pytest.skip("tma-litmus runner not present")
    def const(name, var, seen=()):
        text = (lay / f"{name}.py").read_text()
        m = re.search(rf"^{var} = (.+)$", text, re.M)
        if m:
            v = m.group(1).strip()
            ref = re.fullmatch(r"(\w+)\." + var, v)
            return const(ref.group(1), var) if ref else eval(v)   # noqa: S307 - literal constants
        m = re.search(r"^from \.(\w+) import \(?([^)]*)", text, re.M | re.S)
        if m and var in m.group(2):
            return const(m.group(1), var)
        return () if var == "SEPARATE_CLASSES" else None
    for name, (bucket, weak, sep) in pa.LAYOUT_SCORING.items():
        assert const(name, "AT_RISK_BUCKET") == bucket, name
        assert tuple(const(name, "WEAK_CLASSES")) == weak, name
        assert tuple(const(name, "SEPARATE_CLASSES")) == sep, name


def test_clopper_pearson():
    lo, hi = pa.clopper_pearson(0, 20)
    assert lo == 0 and abs(hi - 0.1684) < 1e-3
    lo, hi = pa.clopper_pearson(20, 20)
    assert abs(lo - 0.8316) < 1e-3 and hi == 1


def group(uuid, arm, launches, weak, invalid=0, occ=9):
    g = pa.Group(pa.Key("NVIDIA H100", uuid, "mpa", "L", "s", "calibration", arm), row=arm, occupancy=occ, regs=29)
    g.launches, g.weak_launches, g.invalid = launches, weak, invalid
    return g


def test_verdicts():
    assert pa.verdict([group("a", "x", 30, 0), group("b", "x", 30, 0)])[0] == "Clean"
    assert pa.verdict([group("a", "x", 30, 3), group("b", "x", 30, 3)])[0] == "Fails"
    assert pa.verdict([group("a", "x", 30, 5), group("b", "x", 30, 2)])[0] == "TRIAGE"
    assert pa.verdict([group("a", "x", 30, 1)])[0] == "TRIAGE"
    assert pa.verdict([group("a", "x", 30, 0, invalid=1)])[0] == "TRIAGE"


def test_weak_enough_pools_small_uuids():
    assert pa.weak_enough([group("a", "none", 20, 18)])["ok"]
    assert not pa.weak_enough([group("a", "none", 20, 17)])["ok"]
    assert pa.weak_enough([group("a", "none", 12, 12), group("b", "none", 12, 11)])["ok"]       # 12/12, 11/12 per UUID
    assert not pa.weak_enough([group("a", "none", 12, 12), group("b", "none", 12, 10)])["ok"]   # 10/12 < 90 %
    assert not pa.weak_enough([group("a", "none", 8, 8), group("b", "none", 8, 8)])["ok"]       # truncated: pool 16 < 20
    assert pa.weak_enough([group("a", "none", 10, 10), group("b", "none", 10, 10)])["ok"]       # truncated: pool 20/20


def test_analyze_cell(tmp_path):
    res = pa.Results()
    for u in ("a", "b"):
        for arm, n, w in (("none", 12, 12), ("none__fc_sr", 16, 0), ("none__fc_sr__plc_all", 12, 12), ("pF", 12, 12),
                          ("pT", 12, 0)):
            res.groups[pa.Key("NVIDIA H100", u, "mpa", "L", "s", "calibration", arm)] = group(u, arm, n, w)
    fc = {("mpa", "none__fc_sr"): {"kind": "new"}, ("mpa", "none__fc_sr__plc_all"): {"kind": "twin_all"}}
    rep = pa.analyze(res, fc)
    cell = rep["cells"][0]
    assert cell["valid"], cell["problems"]
    v = {a["arm"]: a.get("verdict") for a in cell["arms"]}
    assert v["none__fc_sr"] == "Clean" and v["pT"] == "Clean" and v["none"] is None
    kinds = {a["arm"]: a["kind"] for a in cell["arms"]}
    assert kinds["none__fc_sr__plc_all"] == "twin" and kinds["pF"] == "pF"
    # a twin that is not weak makes the cell invalid
    res.groups[pa.Key("NVIDIA H100", "a", "mpa", "L", "s", "calibration", "none__fc_sr__plc_all")].weak_launches = 0
    cell = pa.analyze(res, fc)["cells"][0]
    assert not cell["valid"]
    assert next(a for a in cell["arms"] if a["arm"] == "none__fc_sr")["verdict"] == "Clean (cell not valid)"
    md = pa.markdown(pa.analyze(res, fc))
    assert any("none__fc_sr" in line for line in md)
    json.dumps(pa.analyze(res, fc), default=list)


def test_pair_twin_and_positive_controls(tmp_path):
    """Deviation D1: a clean __plc_pair twin that is closed under relaxed (from the build record) leaves the cell
    valid (the frozen-rule result is kept); any other clean pair twin still invalidates it. Positive controls need
    >= 90 % weak over their launches, with no launch minimum (frozen rule 1)."""
    def fam_group(u, arm, n, w):
        g = pa.Group(pa.Key("NVIDIA H100", u, "mpx", "L", "s", "calibration", arm), row=arm, occupancy=9, regs=29)
        g.launches, g.weak_launches = n, w
        return g
    res = pa.Results()
    for u in ("a", "b"):
        for arm, n, w in (("none", 12, 12), ("pf_i__fc_so", 16, 0), ("pf_i__fc_so__plc_all", 12, 12),
                          ("pf_i__fc_so__plc_pair", 12, 0), ("nosync", 4, 4)):
            res.groups[pa.Key("NVIDIA H100", u, "mpx", "L", "s", "calibration", arm)] = fam_group(u, arm, n, w)
    fc = {("mpx", "pf_i__fc_so"): {"kind": "new"}, ("mpx", "pf_i__fc_so__plc_all"): {"kind": "twin_all"},
          ("mpx", "pf_i__fc_so__plc_pair"): {"kind": "twin_pair"}}
    d1 = {("sm_90a", "mpx", "pf_i__fc_so__plc_pair")}
    cell = pa.analyze(res, fc, d1)["cells"][0]
    assert cell["valid"] and not cell["valid_frozen_rule"], cell
    assert cell["deviation_d1"] and not cell["problems"]
    assert next(a for a in cell["arms"] if a["arm"] == "pf_i__fc_so")["verdict"] == "Clean"
    # without the build record saying it is closed under relaxed, the clean pair twin invalidates the cell
    cell = pa.analyze(res, fc, set())["cells"][0]
    assert not cell["valid"] and any("plc_pair" in p for p in cell["problems"])
    # a positive control below 90 % still invalidates the cell
    res.groups[pa.Key("NVIDIA H100", "a", "mpx", "L", "s", "calibration", "nosync")].weak_launches = 2
    cell = pa.analyze(res, fc, d1)["cells"][0]
    assert not cell["valid"] and any("nosync" in p for p in cell["problems"])
    assert pa.markdown(pa.analyze(res, fc, d1))
