"""scripts/litmus_oracle.py (P3 step 3): entry map, tag selection, model columns and the gate, with
fake checker verdicts (the real check.check is exercised by running the script itself)."""
import importlib.util
import json
import pathlib
from types import SimpleNamespace

import pytest

from fencecut.check import Finding, Report
from fencecut.graph import Sink, Source, unfenced_pairs

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("litmus_oracle", ROOT / "scripts/litmus_oracle.py")
lo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lo)

LITMUS = ROOT / "corpus" / "out" / "litmus"
P7 = ROOT / "tests" / "data" / "p7_predictions.json"


# ---- inputs

def test_entry_map(tmp_path):
    (tmp_path / "mpa.sm_90a.ptx").write_text(
        ".version 8.5\n.visible .entry tl_mpa__none(\n)\n{\n}\n"
        ".visible .entry tl_mpa_relay__pf_l()\n{\n}\n.func helper()\n{\n}\n")
    (tmp_path / "war.sm_90a.ptx").write_text(".entry tl_war__uni()\n{\n}\n")
    (tmp_path / "war.sm_100a.ptx").write_text(".entry tl_war__uni()\n{\n}\n")
    m = lo.entry_map(tmp_path, "sm_90a")
    assert m == {"tl_mpa__none": tmp_path / "mpa.sm_90a.ptx",
                 "tl_mpa_relay__pf_l": tmp_path / "mpa.sm_90a.ptx",
                 "tl_war__uni": tmp_path / "war.sm_90a.ptx"}
    assert set(lo.entry_map(tmp_path, "sm_100a")) == {"tl_war__uni"}


def test_names_and_tags():
    assert lo.entry_name("mpa_relay/pf_l") == "tl_mpa_relay__pf_l"
    assert lo.entry_name("mpa_ca_wg1/wg1_pf_w") == "tl_mpa_ca_wg1__wg1_pf_w"
    assert lo.family_of("mpa_ca_mbar/mbar_cut") == "mpa_ca_mbar"
    assert lo.source_tags("mpa") == {"X", "burst", "Xb", "Xc", "Xr", "Xs"}
    for fam in ("mpa_ca", "mpa_ca_wg1", "mpa_ca_self", "mpa_ca_mbar"):
        assert lo.source_tags(fam) == lo.SOURCE_TAGS | {"ca_wait", "arrive", "young"}


def test_select_by_tag():
    tags = {1: "X", 2: "burst", 3: "Xi", 4: None, 5: "ca_wait", 6: "issue", 7: "stress", 8: "mma"}
    lines = SimpleNamespace(tag=tags.get)
    fg = SimpleNamespace(
        sources=[Source(("out", k), k, "w", "plain") for k in (1, 2, 3, 4)]
        + [Source(("out", 5), 5, "w", "cpasync_wait")],
        sinks=[Sink(("in", k), k, "r", "tma_store") for k in (6, 7, 8)])
    s, t = lo.select(fg, lines, "mpa")
    assert [x.instr for x in s] == [1, 2] and [x.instr for x in t] == [6, 8]
    s, _ = lo.select(fg, lines, "mpa_ca")
    assert [x.instr for x in s] == [1, 2, 5]


def test_model_columns():
    row = {"dir": "G->A", "MC": "A", "MC-blk": "F", "MT": "F", "MI": "A"}
    assert lo.model_value(row, "relaxed") == ("F", "MC-blk")
    assert lo.model_value(row, "strict") == ("F", "MT")
    assert lo.model_value(row, "issuer") == ("A", "MI")
    assert lo.model_value(row, "defensive") == ("A", "MT|MI")
    assert lo.model_value({"MT": "F", "MI": "F"}, "defensive") == ("F", "MT|MI")
    # no MC-blk column (mpa_t, wga, tca): fall back to MC
    assert lo.model_value({"MC": "A"}, "relaxed") == ("A", "MC")
    assert lo.model_value({"MT": "A"}, "defensive") == (None, None)
    assert lo.model_value({}, "issuer") == (None, None)


def test_checker_value_and_row_kind():
    assert [lo.checker_value(v) for v in ("unfenced", "race", "clean", "unverified")] == \
        ["A", "A", "F", "F"]
    assert lo.row_kind({"dir": "G->A"}) == "compare"
    assert lo.row_kind({"dir": "G->A", "class": "cluster"}) == "cluster"
    assert lo.row_kind({"dir": "A->G"}) == "skip"
    assert lo.row_kind({"dir": "G->G"}) == "skip"


def test_select_rows():
    t = {"mpa/none": {}, "mpa/pf_w": {}, "war/uni": {}, "mpa_relay/pf_l": {}}
    assert set(lo.select_rows(t, None)) == set(t)
    assert set(lo.select_rows(t, ["mpa/*", "war/uni"])) == {"mpa/none", "mpa/pf_w", "war/uni"}


# ---- gate, with fake results

def res(row, reading, model, checker, table="predictions", arch="sm_90a", kind="compare", **kw):
    r = {"table": table, "row": row, "family": row.split("/")[0], "arch": arch, "kind": kind,
         "reading": reading, "model": model, "column": "MC-blk",
         "checker_verdict": {"A": "unfenced", "F": "clean"}[checker], "checker": checker,
         "agree": model == checker if kind == "compare" else None,
         "tagged_sources": 2, "tagged_sinks": 1, "tagged_race_notes": 0,
         "untagged_unfenced_pairs": 0, "body_text": row, "body_events": row,
         "finding_scopes": {}}
    r.update(kw)
    return r


def allowlisted_misses(arch="sm_90a"):
    out = [res("war/uni", r, "F", "A", arch=arch) for r in lo.READINGS]
    out.append(res("mpa_relay/pf_l", "relaxed", "F", "A", arch=arch))
    return out


def test_gate_passes_with_exactly_the_allowlisted_misses():
    rs = allowlisted_misses() + [res("mpa/none", r, "A", "A") for r in lo.READINGS]
    rs += [res("mpa_relay/pf_l", r, "A", "A") for r in ("strict", "issuer", "defensive")]
    assert lo.gate(rs) == []
    assert len(lo.ALLOWLIST) == 5


def test_gate_fails_on_new_miss():
    rs = allowlisted_misses() + [res("mpa/pf_w", "issuer", "A", "F")]
    fails = lo.gate(rs)
    assert len(fails) == 1 and "mpa/pf_w" in fails[0] and "miss" in fails[0]


def test_gate_fails_when_allowlisted_row_agrees():
    rs = allowlisted_misses()
    rs[0] = res("war/uni", "relaxed", "F", "F")
    fails = lo.gate(rs)
    assert len(fails) == 1 and "now agrees" in fails[0]


def test_gate_allowlist_is_per_table_and_reading():
    # the same row in another table, or under another reading, is not allowlisted
    assert lo.gate([res("war/uni", "relaxed", "F", "A", table="p7")])
    assert lo.gate([res("mpa_relay/pf_l", "strict", "F", "A")])


def test_gate_tagged_counts():
    assert any("0 tagged sinks" in f for f in lo.gate([res("a/b", "relaxed", "A", "A",
                                                           tagged_sinks=0)]))
    assert any("0 tagged sources" in f for f in lo.gate([res("a/b", "relaxed", "A", "A",
                                                             tagged_sources=0)]))
    # the nowait rows: no source, but a cpasync-unobserved note on a tagged cp.async
    assert lo.gate([res("mpa_ca/nowait", "relaxed", "A", "A", tagged_sources=0,
                        tagged_race_notes=2)]) == []


def test_gate_cluster_rows():
    ok = res("cld/none", "relaxed", "A", "F", table="p7", kind="cluster", cluster_ok=True)
    assert lo.gate([ok]) == []          # verdicts are not compared
    bad = res("cld/none", "relaxed", "A", "A", table="p7", kind="cluster", cluster_ok=False)
    assert any("cluster row" in f for f in lo.gate([bad]))


def test_gate_exception():
    r = {"table": "p7", "row": "x/y", "family": "x", "arch": "sm_90a", "kind": "compare",
         "reading": None, "error": "ValueError: boom"}
    assert lo.gate([r]) == ["p7 x/y sm_90a: exception ValueError: boom"]


def test_confusion_and_markdown():
    rs = allowlisted_misses() + [res("mpa/none", r, "A", "A") for r in lo.READINGS]
    rs += [res("mpa/delay_i", r, "A", "A", body_events="mpa/none") for r in lo.READINGS]
    rs += [res("mpa/none", r, "A", "A", body_text="x", body_events="mpa/none")
           for r in lo.READINGS]
    assert lo.confusion(rs, "predictions", "sm_90a", "relaxed") == \
        {"AA": 2 + 1, "AF": 0, "FA": 2, "FF": 0}
    n, groups = lo.duplicate_bodies(rs, "predictions", "sm_90a", "body_events")
    assert n == 2 and groups == [["mpa/delay_i", "mpa/none", "mpa/none"]]
    md = lo.markdown(rs, lo.gate(rs), ["p7:mpa_ca/gen_rd (G->G)"], [], ["sm_90a"],
                     ["predictions"])
    assert "Gate: PASS" in md
    assert "every-path vs some-path" in md and "one-way ::read" in md
    assert "(allowlisted)" in md and "mpa_ca/gen_rd" in md


# ---- the P7 table

def test_p7_table_shape():
    doc = json.loads(P7.read_text())
    rows = doc["rows"]
    fams = {r["family"] for r in rows.values()}
    assert fams == {"mpa_t", "wga", "tca", "mpa_ca", "mpa_ca_wg1", "mpa_ca_self", "mpa_ca_mbar",
                    "cld"}
    for name, r in rows.items():
        assert name.split("/")[0] == r["family"]
        assert 870 <= r["catalog_line"] <= 1190
        assert r["dir"] in ("G->A", "G->G")
        for col in ("M0", "MB", "MC", "MC-blk", "MT", "MI"):
            assert r.get(col, "F") in ("A", "F"), (name, col)
    # mpa_ca*: MC = MC-blk = M★ (one CTA)
    for name, r in rows.items():
        if r["family"].startswith("mpa_ca"):
            assert r["MC"] == r["MC-blk"] == r["Mstar"], name
    g2a = [n for n, r in rows.items() if r["dir"] == "G->A" and r.get("class") != "cluster"]
    assert len(g2a) == 47
    assert sum(r.get("class") == "cluster" for r in rows.values()) == 7
    assert "gla" not in fams


def test_p7_rows_have_entries():
    if not LITMUS.exists():
        pytest.skip("corpus/out/litmus not built")
    names = set()
    for arch in lo.ARCHS:
        names |= set(lo.entry_map(LITMUS, arch))
    rows = json.loads(P7.read_text())["rows"]
    assert [n for n in rows if lo.entry_name(n) not in names] == []


# ---- end to end on real litmus PTX, with a fake checker (relaxed only, from unfenced_pairs)

def fake_check(fg, readings, sources, sinks, address, explain, file=""):
    ss = {s.instr: s for s in sources}
    ts = {t.instr: t for t in sinks}
    fs = [Finding("relaxed", "pair", b, "w->async-r", "po", [a],
                  scope="cluster" if ss[a].cluster or ts[b].cluster else "cta")
          for (a, b) in unfenced_pairs(fg) if a in ss and b in ts]
    v = ("unfenced" if any(f.scope == "cta" for f in fs) else
         "race" if any(n.kind == "cpasync-unobserved" for n in fg.notes) else "clean")
    return Report(file, fg.func.name, "", {r: v for r in lo.READINGS}, fs)


def test_run_on_litmus_with_fake_checker():
    if not (LITMUS / "mpa.sm_90a.ptx").exists():
        pytest.skip("litmus PTX not built")
    pred = {"mpa/none": {"dir": "G->A", "MC-blk": "A", "MT": "A", "MI": "A"},
            "mpa/pf_w": {"dir": "G->A", "MC-blk": "F", "MT": "F", "MI": "A"},
            "mpa_relay/pf_l": {"dir": "G->A", "MC-blk": "F", "MT": "A", "MI": "A"},
            "mpc/v_bar": {"dir": "A->G"}}
    p7 = {k: v for k, v in json.loads(P7.read_text())["rows"].items()
          if k in ("mpa_ca/nowait", "mpa_ca_mbar/mbar_cut", "cld/none")}
    results, skipped, missing = lo.run({"predictions": pred, "p7": p7}, ["sm_90a"], LITMUS,
                                       check_fn=fake_check, log=lambda *a: None)
    rel = {r["row"]: r for r in results if r["reading"] == "relaxed"}
    assert skipped == ["predictions:mpc/v_bar (A->G)"] and missing == []
    assert rel["mpa/none"]["checker"] == "A" and rel["mpa/none"]["agree"]
    assert rel["mpa/pf_w"]["checker"] == "F" and rel["mpa/pf_w"]["agree"]
    assert (rel["mpa/none"]["tagged_sources"], rel["mpa/none"]["tagged_sinks"]) == (2, 1)
    assert rel["mpa/none"]["untagged_unfenced_pairs"] == 1        # the issuer's own @Xi store
    assert rel["mpa_relay/pf_l"]["agree"] is False                # the allowlisted miss
    assert rel["mpa_ca/nowait"]["checker_verdict"] == "race"
    assert rel["mpa_ca/nowait"]["tagged_sources"] == 0
    assert rel["mpa_ca/nowait"]["tagged_race_notes"] == 2
    assert rel["mpa_ca_mbar/mbar_cut"]["tagged_sources"] == 1      # the cp.async.mbarrier.arrive
    assert rel["cld/none"]["kind"] == "cluster" and rel["cld/none"]["cluster_ok"]
    assert rel["cld/none"]["cluster_sources"] == 2
    fails = lo.gate(results)
    assert not any("mpa_relay/pf_l sm_90a relaxed" in f for f in fails)
