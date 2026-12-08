"""The P5 count study (eval/count_study.py): populations, family map, cheaper/equal/dearer counts,
dedupe and the address filter on hand-written rows, plus the saved P4 rows if they exist."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLACE = ROOT / "results/place.jsonl"
needs_place = pytest.mark.skipif(not PLACE.exists(), reason="results/place.jsonl not found (run scripts/check_place.py)")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cs = _load("count_study", ROOT / "eval/count_study.py")


def _row(file, entry, op, mode, cost=0, added=(), kept=(), removed=(), pinned=None, residue=(),
         shipped=0, fences=None, suite="cutlass", fingerprint=None, exact=True):
    return {"file": file, "suite": suite, "arch": file.rsplit(".", 2)[-2], "key": file, "entry": entry,
            "operation": op, "mode": mode, "added": list(added), "kept": list(kept),
            "removed": list(removed), "pinned": pinned or {}, "split": [], "cost": cost,
            "shipped": shipped if op == "optimize" else 0,
            "fences": len(added) + len(kept) if fences is None else fences, "guarded": 0,
            "lower_bound": cost, "exact": None if mode.startswith("at-use") else exact,
            "candidate": "", "residue": list(residue), "unfixable": [], "cluster_skipped": 0,
            "by_role": {"accessor": 0, "issuer": cost, "same-thread": 0, "other": 0}, "ntid": 256,
            "fingerprint": fingerprint or f"{file}:{entry}", "time_s": 0.01, "notes": [],
            "checks": {"big": "x" * 10}}


def _entry(file, entry, repair, optimize, **kw):
    """repair/optimize: mode -> dict of _row kwargs (missing modes copy relaxed)."""
    rows = []
    for op, spec in (("repair", repair), ("optimize", optimize)):
        for mode in cs.MODES:
            rows.append(_row(file, entry, op, mode, **{**kw, **spec.get(mode, spec["relaxed"])}))
    return rows


F = "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx"


def test_population_split():
    def e(repair, optimize):
        return cs.group_entries(_entry(F, "k", {"relaxed": repair}, {"relaxed": optimize}))[(F, "k")]
    assert cs.population(e({"added": ["Before(stmt=1)"], "cost": 10}, {})) == "findings"
    assert cs.population(e({"residue": [[1, 2]]}, {})) == "residue-only"
    assert cs.population(e({}, {"shipped": 80, "kept": ["s"]})) == "clean+owned"
    assert cs.population(e({}, {"pinned": {"3": "cluster"}})) == "clean, pinned only"
    assert cs.population(e({}, {})) == "clean, no fence"


def test_family_map_and_stems():
    assert cs.stem_of(F) == "gemm_sm90_coop_c1"
    assert cs.family_of("cutlass", F) == "CUTLASS Hopper TMA-store GEMM (ours)"
    assert cs.family_of("cutlass", "corpus/out/cutlass/gemm_sm90_pingpong_c1.sm_90a.ptx") == \
        "CUTLASS Hopper TMA-store GEMM (ours)"
    assert cs.family_of("cutlass", "corpus/out/cutlass/cutlass_ex88.sm_90a.ptx") == "CUTLASS Hopper FMHA (ex88)"
    assert cs.family_of("triton", "corpus/out/triton/attn_fwd_ws.sm_100a.ptx") == "Triton fused attention"
    assert cs.family_of("bughunt", "corpus/out/bughunt/tk_mamba2.sm_90a.ptx") == "ThunderKittens"
    assert cs.family_of("cutlass", "corpus/out/cutlass/unknown_kernel.sm_90a.ptx") is None
    assert cs.family_of("triton", F) is None          # the suite is part of the key


@needs_place
def test_family_map_covers_every_real_file():
    files = set()
    for r in cs.stream_rows(PLACE):
        if r["suite"] in cs.REAL:
            files.add((r["suite"], r["file"]))
    assert files
    unmapped = sorted(f for s, f in files if cs.family_of(s, f) is None)
    assert not unmapped, f"add these to FAMILIES in eval/count_study.py: {unmapped}"


def test_cheaper_equal_dearer():
    rows = []
    # Study A: three clean entries, shipped 80; relaxed 30 (cheaper), 80 (equal), 90 (dearer)
    for name, cost in (("a", 30), ("b", 80), ("c", 90)):
        rows += _entry(F, name, {"relaxed": {}},
                       {"relaxed": {"cost": cost, "shipped": 80, "kept": ["s"], "removed": ["t"]},
                        "strict": {"cost": 80, "shipped": 80, "kept": ["s", "t"]}})
    ent = cs.group_entries(rows)
    es = [ent[(F, n)] for n in "abc"]
    st = cs.study_stats(es, "optimize", cs.baseline_a)
    assert (st["relaxed"]["cheaper"], st["relaxed"]["equal"], st["relaxed"]["dearer"]) == (1, 1, 1)
    assert st["relaxed"]["cost"] == 200 and st["relaxed"]["baseline_cost"] == 240
    assert st["relaxed"]["baseline_fences"] == 6          # kept + removed of the optimize row
    assert st["strict"]["equal"] == 3
    assert cs.ced(es, "optimize", "relaxed", cs.baseline_a) == {"entries": 3, "cheaper": 1, "equal": 1, "dearer": 1}
    # Study B: baseline is the at-use repair
    rows = _entry(F, "d", {"relaxed": {"cost": 10, "added": ["x"]}, "at-use": {"cost": 40, "added": ["x"] * 4}},
                  {"relaxed": {}})
    e = cs.group_entries(rows)[(F, "d")]
    assert cs.baseline_b(e) == {"cost": 40, "fences": 4}
    sb = cs.study_stats([e], "repair", cs.baseline_b)
    assert sb["relaxed"]["cheaper"] == 1 and sb["at-use"]["equal"] == 1
    assert sb["relaxed"]["with_bound"] == 1 and sb["at-use"]["with_bound"] == 0


def test_dedupe_by_fingerprint():
    rows = (_entry(F, "k1", {"relaxed": {}}, {"relaxed": {}}, fingerprint="same") +
            _entry(F, "k2", {"relaxed": {}}, {"relaxed": {}}, fingerprint="same") +
            _entry(F, "k3", {"relaxed": {}}, {"relaxed": {}}, fingerprint="other"))
    rows.append(dict(rows[0], cost=99))                   # a repeated (file, entry, op, mode): last wins
    kept, dropped = cs.dedupe_fingerprint(rows)
    assert {r["entry"] for r in kept} == {"k1", "k3"}
    assert dropped == {"cutlass": 1}
    assert len(kept) == 2 * 2 * len(cs.MODES)


def test_address_filter_one_checker_row(tmp_path):
    findings = [
        {"reading": "relaxed", "kind": "pair", "target": 10, "tags": ["one-location-only"]},
        {"reading": "relaxed", "kind": "pair", "target": 10, "tags": ["may-alias"]},       # keeps 10
        {"reading": "relaxed", "kind": "pair", "target": 20, "tags": ["one-location-only"]},  # 20 goes
        {"reading": "relaxed", "kind": "pair", "target": 30, "tags": []},
        {"reading": "strict", "kind": "handoff", "target": 40, "tags": []},                  # not relaxed
    ]
    a = cs.address_targets(findings)
    assert a == {"targets": 3, "address_filtered": 2, "findings": 4, "one_location_only_findings": 2}
    path = tmp_path / "checker.jsonl"
    path.write_text(json.dumps({"file": "corpus/out/triton/x.sm_90a.ptx", "entry": "k", "findings": findings}) +
                    "\n" + json.dumps({"file": "corpus/out/triton/x.sm_90a.ptx", "entry": "other",
                                       "findings": findings[:1]}) + "\n")
    per, by_suite = cs.address_filter(path, {("corpus/out/triton/x.sm_90a.ptx", "k")})
    assert per == {("corpus/out/triton/x.sm_90a.ptx", "k"): a}
    assert by_suite == {"triton": {"findings": 5, "one_location_only": 3}}


def test_end_to_end_on_handwritten_rows(tmp_path):
    rows = (_entry(F, "clean", {"relaxed": {}}, {"relaxed": {"cost": 30, "shipped": 80, "kept": ["s"]}}) +
            _entry(F, "bug", {"relaxed": {"cost": 10, "added": ["x"]}, "at-use": {"cost": 40, "added": ["x"] * 4}},
                   {"relaxed": {}}) +
            _entry("corpus/out/litmus/mpa.sm_90a.ptx", "t", {"relaxed": {"cost": 1, "added": ["x"]}},
                   {"relaxed": {}}, suite="litmus"))
    place = tmp_path / "place.jsonl"
    place.write_text("".join(json.dumps(r) + "\n" for r in rows))
    md, js = tmp_path / "cs.md", tmp_path / "cs.json"
    assert cs.main(["--rows", str(place), "--checker", str(tmp_path / "none.jsonl"),
                    "--out-md", str(md), "--out-json", str(js)]) == 0
    res = json.loads(js.read_text())
    assert res["populations"]["findings"]["entries"] == 1
    assert res["populations"]["clean+owned"]["entries"] == 1
    assert res["study_a"]["by_mode"]["relaxed"]["cheaper"] == 1
    assert res["study_b"]["by_mode"]["relaxed"]["cheaper"] == 1
    assert res["study_b"]["address_filter"]["total"]["missing_checker_rows"] == 1
    assert res["consistency"]["summary_found"] is False
    assert res["consistency"]["totals"]["litmus"]["repair"]["relaxed"]["cost"] == 1
    text = md.read_text()
    assert "static units" in text.lower() and "Study B" in text and "geometric" not in text


@needs_place
def test_saved_rows_numbers(tmp_path):
    md, js = tmp_path / "cs.md", tmp_path / "cs.json"
    assert cs.main(["--out-md", str(md), "--out-json", str(js)]) == 0
    res = json.loads(js.read_text())
    P = res["populations"]
    assert [P[p]["entries"] for p in ("findings", "clean+owned", "clean, pinned only", "clean, no fence")] == \
        [80, 31, 9, 66]
    assert P["residue-only"]["entries"] == 0
    assert res["real_entries"] == 186 and not res["unmapped_files"]
    assert sum(v for k, v in res["dedupe_dropped_entries"].items() if k in cs.REAL) == 0
    a = res["study_a"]["by_mode"]
    assert (a["relaxed"]["entries"], a["relaxed"]["cheaper"], a["relaxed"]["equal"], a["relaxed"]["dearer"]) == \
        (31, 24, 7, 0)
    sv = res["study_a"]["strict_vs_shipped"]
    assert sv["strict_equal_shipped"] == 28
    assert sv["unweighted_equal_shipped"] == 31
    b = res["study_b"]["by_mode"]["relaxed"]
    assert (b["entries"], b["cheaper"], b["equal"], b["dearer"]) == (80, 72, 8, 0)
    w = res["study_b"]["without_ex77"]["relaxed"]
    assert (w["entries"], w["cheaper"], w["equal"], w["dearer"]) == (48, 40, 8, 0)
    g = res["study_b"]["fence_gap"]
    assert g["fences"] == {"unweighted": 169, "strict": 223, "relaxed": 367, "at-use": 4443}
    assert g["cheapest_units"] == "relaxed" and g["ex77"]["equal"]
    assert "a min-cut repair needs 169–367 fences" in md.read_text()
    oi = res["study_a"]["one_idiom"]
    if not oi["missing_ptx"]:
        ex88 = oi["files"]["corpus/out/cutlass/cutlass_ex88.sm_90a.ptx"]
        assert (ex88["at_site"], ex88["fences"]) == (132, 162)
        assert all(d["at_site"] == d["ptx_fences"] == d["shipped_fences"] for d in oi["families"].values())
    tw = res["study_a"]["triton_wins"]
    assert len(tw) == 1 and tw[0]["relaxed_cost"] == tw[0]["at-use_cost"] and tw[0]["relaxed_guarded"] > 0
    if (ROOT / "results/place-summary.json").exists():
        assert res["consistency"]["equal"], res["consistency"]["mismatches"][:5]


PTX = """\
.visible .entry k1(
\t.param .u64 p
)
{
\t.loc\t2 736 7, function_name $L__info_string1, inlined_at 2 864 13
\t.loc\t1 790 5, function_name $L__info_string2, inlined_at 2 736 7
\tfence.proxy.async.shared::cta;
\t.local .align 8 .b8 x[8];
\t.loc\t2 736 7, function_name $L__info_string1, inlined_at 2 915 7
\t.loc\t1 790 5, function_name $L__info_string2, inlined_at 2 736 7
\tfence.proxy.async.shared::cta;
}
.entry k2()
{
\t.loc\t3 10 1
\tfence.proxy.async.shared::cta;
}
\t.file\t1 "/x/cutlass/arch/barrier.h"
\t.file\t2 "/x/sm90_epilogue_tma_warpspecialized.hpp"
\t.file\t3 "/x/other.hpp"
"""


def test_fence_sources(tmp_path):
    path = tmp_path / "k.ptx"
    path.write_text(PTX)
    assert cs.fence_sources(path) == {
        "k1": [("sm90_epilogue_tma_warpspecialized.hpp:736", "sm90_epilogue_tma_warpspecialized.hpp:864"),
               ("sm90_epilogue_tma_warpspecialized.hpp:736", "sm90_epilogue_tma_warpspecialized.hpp:915")],
        "k2": [("other.hpp:10", None)]}


def test_fence_gap_sentence():
    by_mode = {m: {"fences": f, "cost": c} for m, f, c in
               (("unweighted", 2, 30), ("strict", 3, 40), ("relaxed", 4, 20), ("at-use", 9, 90))}
    fam = {"ex77": {"files": ["cutlass_ex77.sm_100a"],
                    "modes": {m: {"fences": 1, "cost": 5} for m in ("unweighted", "strict", "relaxed")}}}
    g = cs.fence_gap(by_mode, fam)
    assert g["fences"] == {"unweighted": 2, "strict": 3, "relaxed": 4, "at-use": 9}
    assert g["cheapest_units"] == "relaxed" and g["ex77"]["equal"]
    text = cs._fence_gap(g)
    assert "needs 2–4 fences (unweighted 2, strict 3, relaxed 4; relaxed is the cheapest" in text
    assert "at-use needs 9" in text and "relaxed = strict = unweighted" in text
