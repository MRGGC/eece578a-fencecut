"""The P4 corpus gate (scripts/check_place.py) and the static table (eval/static.py), on one
synthetic file, one litmus file and hand-written rows."""
import importlib.util
import json
import pathlib
import shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
WAR = ROOT / "corpus/out/litmus/war.sm_90a.ptx"
needs_fig2 = pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")
needs_cuda = pytest.mark.skipif(any(shutil.which(t) is None for t in ("ptxas", "nvcc", "nvdisasm",
                                                                       "systemd-run")),
                                reason="CUDA tools or systemd-run not found")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cp = _load("check_place", ROOT / "scripts/check_place.py")
static = _load("static_table", ROOT / "eval/static.py")

ROW_KEYS = {"file", "suite", "arch", "key", "entry", "operation", "mode", "added", "kept", "removed",
            "pinned", "split", "cost", "shipped", "fences", "guarded", "lower_bound", "exact",
            "candidate", "residue", "unfixable", "cluster_skipped", "by_role", "ntid", "fingerprint",
            "time_s", "notes", "checks", "place_s", "check_s", "ptxas_s"}


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@needs_fig2
def test_gate_on_fig2(tmp_path, capsys):
    out = tmp_path / "place.jsonl"
    rc = cp.main(["--suites", "synthetic", "--files", "synthetic/fig2_none.sm_90a", "--out", str(out)])
    assert rc == 0, capsys.readouterr().out
    rows = _rows(out)
    modes, ops = set(cp.MODES), set(cp.OPERATIONS)
    entries = {r["entry"] for r in rows}
    assert len(rows) == len(entries) * len(modes) * len(ops)
    assert {(r["operation"], r["mode"]) for r in rows} == {(o, m) for o in ops for m in modes}
    for r in rows:
        assert ROW_KEYS <= set(r), ROW_KEYS - set(r)
        assert r["suite"] == "synthetic" and r["arch"] == "sm_90a"
        assert r["file"] == "corpus/out/synthetic/fig2_none.sm_90a.ptx"
        c = r["checks"]
        assert {"diff", "rerun", "identity"} <= set(c)
        assert c["diff"]["ok"] and c["rerun"]["ok"]
        assert ("asyncgen" in c) == (r["operation"] == "optimize")
        if r["mode"] in ("at-use", "at-use+hoist"):
            assert r["lower_bound"] is None and r["exact"] is None
    # Figure 2 (plan fact 12): relaxed repair costs 20 static units, at most at-use's cost
    rel = next(r for r in rows if r["operation"] == "repair" and r["mode"] == "relaxed")
    au = next(r for r in rows if r["operation"] == "repair" and r["mode"] == "at-use")
    assert rel["cost"] <= au["cost"]
    summary = json.loads((tmp_path / "place-summary.json").read_text())
    assert summary["ok"]
    assert all(summary["gates"][g]["violations"] == 0 for g in cp.GATES)
    assert summary["gates"]["diff"]["checked"] == len(rows)
    assert summary["counts"]["synthetic"]["repair"]["relaxed"]["entries"] == len(entries)
    files = _rows(tmp_path / "place-files.jsonl")
    assert len(files) == 1 and files[0]["entries"] == len(entries) and files[0]["peak_rss_mb"] > 0
    assert summary["run"]["files"] == 1 and summary["run"]["seconds"] > 0

    # --resume: nothing left to do, nothing appended
    rc = cp.main(["--suites", "synthetic", "--files", "synthetic/fig2_none.sm_90a", "--out", str(out),
                  "--resume"])
    assert rc == 0
    assert len(_rows(out)) == len(rows)
    assert len(_rows(tmp_path / "place-files.jsonl")) == 1


@needs_fig2
def test_resume_runs_only_the_missing_modes(tmp_path):
    out = tmp_path / "p.jsonl"
    args = ["--suites", "synthetic", "--files", "fig2_none.sm_90a.ptx", "--out", str(out),
            "--operations", "repair"]
    assert cp.main(args + ["--modes", "relaxed"]) == 0
    first = _rows(out)
    assert {r["mode"] for r in first} == {"relaxed"}
    assert cp.main(args + ["--modes", "relaxed", "at-use", "--resume"]) == 0
    rows = _rows(out)
    assert rows[:len(first)] == first
    assert {r["mode"] for r in rows[len(first):]} == {"at-use"}
    summary = json.loads((tmp_path / "p-summary.json").read_text())
    assert summary["gates"]["relaxed_le_at_use"]["checked"] == len(first)


@needs_fig2
def test_limit_and_files_filter(tmp_path):
    out = tmp_path / "p.jsonl"
    assert cp.main(["--suites", "synthetic", "--files", "synthetic/fig2_*", "--limit", "1",
                    "--operations", "repair", "--modes", "at-use", "--out", str(out)]) == 0
    assert len({r["file"] for r in _rows(out)}) == 1


def _row(**kw):
    base = {"file": "corpus/out/litmus/x.sm_90a.ptx", "suite": "litmus", "arch": "sm_90a",
            "key": "litmus/x.sm_90a", "entry": "k", "operation": "repair", "mode": "relaxed",
            "added": [], "kept": [], "removed": [], "pinned": {}, "split": [], "cost": 0, "shipped": 0,
            "fences": 0, "guarded": 0, "lower_bound": 0, "exact": True, "candidate": "single",
            "residue": [], "unfixable": [], "cluster_skipped": 0,
            "by_role": {"accessor": 0, "issuer": 0, "same-thread": 0, "other": 0}, "ntid": 128,
            "fingerprint": "", "time_s": 0.01, "notes": [], "place_s": 0.0, "check_s": 0.0, "ptxas_s": 0.0,
            "checks": {"diff": {"ok": True}, "identity": {"clean_input": True, "open_input": 0,
                                                          "identical": True, "file_identical": True},
                       "rerun": {"ok": True, "left": 0, "left_relaxed": 0, "worse": [],
                                 "verdict_before": {}, "verdict_after": {}}}}
    base.update(kw)
    if "checks" not in kw and base["added"]:          # an entry that needed a fence: open input
        base["checks"]["identity"] = {"clean_input": False, "open_input": 1, "identical": False,
                                      "file_identical": False}
    return base


def test_summarize_finds_violations():
    added = ["Before(guard=None, stmt=3)"]
    open_in = {"clean_input": False, "open_input": 1, "identical": False, "file_identical": False}
    rows = [
        # relaxed repair: LB above cost, and more expensive than at-use
        _row(mode="relaxed", added=added, cost=40, lower_bound=50, exact=False, fences=1,
             checks={**_row()["checks"], "identity": open_in}),
        _row(mode="at-use", added=added, cost=30, lower_bound=None, exact=None, fences=1,
             checks={**_row()["checks"], "identity": open_in}),
        # strict: cheaper than relaxed's bound, no unfixable source
        _row(mode="strict", added=added, cost=10, lower_bound=10, fences=1,
             checks={**_row()["checks"], "identity": open_in}),
        # a clean entry that got a fence
        _row(entry="clean", mode="relaxed", added=added, cost=1, lower_bound=1, fences=1,
             checks=_row()["checks"]),
        # unweighted: bound in fence units above the fence count
        _row(entry="u", mode="unweighted", added=added, cost=320, lower_bound=2, fences=1,
             checks={**_row()["checks"], "identity": open_in}),
        # optimize on a clean input above shipped; another on an open input (legitimate, skipped)
        _row(entry="o", operation="optimize", mode="relaxed", cost=20, shipped=10, lower_bound=20,
             checks={**_row()["checks"], "asyncgen": {"ok": True, "new": 0, "before": 0, "after": 0}}),
        _row(entry="o2", operation="optimize", mode="relaxed", cost=20, shipped=10, lower_bound=20,
             checks={**_row()["checks"], "identity": open_in,
                     "asyncgen": {"ok": False, "new": 1, "before": 0, "after": 1}}),
        # a failing diff and a refused file
        _row(entry="d", mode="defensive", lower_bound=0, checks={**_row()["checks"], "diff": {"ok": False, "problems": ["x"]}}),
        {"file": "corpus/out/litmus/old.sm_90a.ptx", "suite": "litmus", "arch": "sm_90a", "entry": None,
         "operation": "repair", "mode": "relaxed", "skipped": ".version 7.8 is below 8.0"},
    ]
    s = cp.summarize(rows, [])
    g = s["gates"]
    assert not s["ok"]
    assert g["lb_le_cost"]["violations"] == 1
    assert g["relaxed_le_at_use"]["violations"] == 1
    assert g["lb_relaxed_le_strict"]["violations"] == 1
    assert g["repair_identical"]["violations"] == 1
    assert g["repair_identical"]["examples"][0]["entry"] == "clean"
    assert g["lb_le_fences"]["violations"] == 1
    assert g["optimize_le_shipped"]["violations"] == 1 and g["optimize_le_shipped"]["skipped"] == 1
    assert g["optimize_gt_shipped_info"]["violations"] == 1
    assert g["asyncgen"]["violations"] == 1
    assert g["diff"]["violations"] == 1
    assert g["exception"]["violations"] == 0
    assert len(s["skipped"]) == 1
    assert s["counts"]["litmus"]["repair"]["relaxed"]["skipped_files"] == 1
    assert s["exact_share"]["repair/relaxed"] == {"exact": 1, "of": 2, "share": 0.5, "by_flow": 1,
                                                  "by_milp": 0, "milp_better": 0, "milp_unproven": 0}
    # a row certified by the placer's MILP, one where it found a better cut, one left unproven
    m = [_row(entry="m1", mode="strict", exact=True, notes=["milp optimal: 10 vs heuristic 10 (0.1 s)"]),
         _row(entry="m2", mode="strict", exact=True, candidate="milp<seq:strict.A",
              notes=["milp optimal: 9 vs heuristic 10 (0.1 s)"]),
         _row(entry="m3", mode="strict", exact=False, notes=["milp time_limit: 10 vs heuristic 10 (10 s)"])]
    e = cp.summarize(m, [])["exact_share"]["repair/strict"]
    assert (e["exact"], e["of"], e["by_flow"], e["by_milp"], e["milp_better"], e["milp_unproven"]) == (2, 3, 0, 2, 1, 1)


def test_summarize_resume_keeps_the_last_row():
    rows = [_row(checks={**_row()["checks"], "diff": {"ok": False, "problems": []}}), _row()]
    assert cp.summarize(rows, [])["gates"]["diff"]["violations"] == 0


def test_static_table_from_handwritten_rows(tmp_path):
    rows = [
        _row(mode=m, cost=c, lower_bound=lb,
             exact=None if lb is None else (lb == 1 if m == "unweighted" else lb == c),
             notes=["milp optimal: 40 vs heuristic 40 (0.1 s)"] if m == "strict" else [],
             added=["Before(guard=None, stmt=3)"] if c else [], fences=1 if c else 0,
             by_role={"accessor": 0, "issuer": c, "same-thread": 0, "other": 0})
        for m, c, lb in (("relaxed", 20, 20), ("strict", 40, 40), ("defensive", 50, 45),
                         ("unweighted", 20, 1), ("at-use", 320, None), ("at-use+hoist", 20, None))
    ] + [_row(entry="zero", mode="relaxed"),
         _row(operation="optimize", mode="relaxed", cost=110, shipped=320, lower_bound=110,
              kept=[7], removed=[8, 9])]
    path = tmp_path / "place.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = tmp_path / "place-files.jsonl"
    files.write_text(json.dumps({"file": rows[0]["file"], "key": "litmus/x.sm_90a", "suite": "litmus",
                                 "arch": "sm_90a", "entries": 2, "seconds": 1.5, "peak_rss_mb": 99.0,
                                 "peak_rss_children_mb": 0.0, "ptxas_runs": 0}) + "\n")
    assert static.main(["--rows", str(path)]) == 0         # no summary file: recomputed
    text = (tmp_path / "place-table.md").read_text()
    assert "static units" in text
    low = text.lower()
    assert "executions" not in low.replace("not executions", "") and "cycles" not in low.replace("not cycles", "")
    assert "## Totals per suite x operation x mode" in text and "## Gates" in text
    # the per-kernel line reads across the modes
    line = next(l for l in text.splitlines() if l.startswith("| litmus/x.sm_90a | `k` | 20 | 40 | 50 | 20 | 320 | 20 |"))
    assert line.endswith("| defensive | strict | 0 | 0 |")    # not exact; certified by the MILP
    assert "1 entry with cost 0 in every mode" in text          # 'zero' is not listed
    assert "| litmus | optimize | relaxed |" in text
    assert "99.0" in text and "1.5" in text                     # peak memory and time
    assert "Overall: **ok**" in text
    # --all-kernels lists the zero entry
    static.main(["--rows", str(path), "--all-kernels", "--out", str(tmp_path / "all.md")])
    assert "`zero`" in (tmp_path / "all.md").read_text()


@needs_cuda
@pytest.mark.skipif(not WAR.exists(), reason="run corpus/build.py litmus first")
def test_gate_with_ptxas_and_sass_on_one_litmus_file(tmp_path):
    out = tmp_path / "p.jsonl"
    rc = cp.main(["--suites", "litmus", "--files", "litmus/war.sm_90a", "--operations", "repair",
                  "--modes", "relaxed", "at-use", "--sass", "--out", str(out), "--work", str(tmp_path)])
    rows = _rows(out)
    assert rc == 0, json.loads((tmp_path / "p-summary.json").read_text())["gates"]
    for r in rows:
        p = r["checks"]["ptxas"]
        assert p["ok"] and p["input_ok"]
        assert p["registers"][0] is not None and p["registers"][1] is not None
        assert r["checks"]["sass"]["gated"] and r["checks"]["sass"]["ok"]
    files = _rows(tmp_path / "p-files.jsonl")
    # the input once, plus one run per distinct output text (relaxed and at-use may coincide)
    assert 2 <= files[0]["ptxas_runs"] <= 3


def test_milp_options_pass_through(monkeypatch, tmp_path):
    """--no-milp / --milp-time reach place_module; without them place's own defaults apply."""
    seen = []

    def fake(mod, graphs, mode, op, **options):
        seen.append(options)
        raise cp.PlaceError("stop here")

    monkeypatch.setattr(cp, "place_module", fake)
    args = ["--suites", "synthetic", "--files", "synthetic/fig2_none.sm_90a", "--operations", "repair",
            "--modes", "relaxed", "--out", str(tmp_path / "p.jsonl")]
    if not FIG2.exists():
        pytest.skip("run corpus/build.py synthetic first")
    cp.main(args)
    cp.main(args + ["--no-milp", "--milp-time", "2.5"])
    assert "milp" not in seen[0] and "milp_time" not in seen[0]
    assert seen[1]["milp"] is False and seen[1]["milp_time"] == 2.5
    rows = _rows(tmp_path / "p.jsonl")
    assert rows[0]["skipped"] == "stop here" and rows[0]["entry"] is None
