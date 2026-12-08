"""fencecut repair / optimize from the command line (P4 Wave B)."""
import json
import pathlib

import pytest

from fencecut.cli import main

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
FENCE = "fence.proxy.async.shared::cta;"

pytestmark = pytest.mark.skipif(not FIG2.exists(), reason="corpus not built")


def test_repair_relaxed_figure2(tmp_path, capsys):
    out, table = tmp_path / "o.ptx", tmp_path / "t.jsonl"
    assert main(["repair", str(FIG2), "-o", str(out), "--verify", "--table", str(table)]) == 0
    text = capsys.readouterr().out
    assert "cost 20 static units, lower bound 20 (exact)" in text
    assert "diff ok; rerun ok" in text
    assert out.read_text().count(FENCE) == FIG2.read_text().count(FENCE) + 2
    (row,) = [json.loads(l) for l in table.read_text().splitlines()]
    assert row["mode"] == "relaxed" and row["operation"] == "repair" and row["cost"] == 20
    assert row["checks"]["rerun"]["ok"] and row["checks"]["diff"]["ok"]


@pytest.mark.parametrize("mode", ["strict", "defensive", "at-use", "at-use+hoist", "unweighted"])
def test_repair_every_mode_verifies(tmp_path, mode):
    assert main(["repair", str(FIG2), "-o", str(tmp_path / "o.ptx"), "--mode", mode, "--verify"]) == 0


def test_optimize_prints_the_banner(tmp_path, capsys):
    assert main(["optimize", str(FIG2), "-o", str(tmp_path / "o.ptx"), "--verify"]) == 0
    text = capsys.readouterr().out
    assert "measures what M* is worth" in text and "async->generic ok" in text


def test_old_ptx_is_refused(tmp_path, capsys):
    old = tmp_path / "old.ptx"
    old.write_text(FIG2.read_text().replace(".version 8.", ".version 7.", 1)
                   .replace(".version 9.", ".version 7.", 1))
    assert main(["repair", str(old), "-o", str(tmp_path / "o.ptx")]) == 2
    assert "below 8.0" in capsys.readouterr().err


MPX = ROOT / "corpus/out/litmus/mpx.sm_90a.ptx"


@pytest.mark.skipif(not MPX.exists(), reason="corpus not built")
def test_optimize_pins_a_fence_on_a_new_async_generic_route():
    """D4.6 (found by the litmus re-placement): strict optimize would move the issuer's loop fence,
    which also blocked TMA store -> bulk wait -> hub -> generic write; it must be pinned instead."""
    from fencecut import graph, placecheck
    from fencecut.classify import module_symbols
    from fencecut.place import ASYNCGEN_PIN, place_module
    from fencecut.ptx import parse_file
    mod = parse_file(str(MPX))
    sym = module_symbols(mod)
    (f,) = [f for f in mod.entries() if f.name == "tl_mpx__pf_i"]
    fg = graph.build_graph(mod, f, (set(sym[0]), set(sym[1])))
    text, (res,) = place_module(mod, [fg], "strict", "optimize")
    (note,) = [n for n in res.notes if n.startswith("optimize safety")]
    assert ASYNCGEN_PIN in note and ASYNCGEN_PIN not in res.pinned.values()   # kept, not pinned
    assert res.fences == len(res.added) + len(res.kept)
    assert sum(res.by_role.values()) == res.cost
    assert res.lower_bound <= res.cost and res.exact == (res.cost == res.lower_bound)
    placecheck.rerun(mod.text, text, [res], "strict", "optimize")
    assert res.checks["asyncgen"]["ok"] and res.checks["rerun"]["ok"] and res.checks["cluster"]["ok"]
