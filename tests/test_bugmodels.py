"""The P8 bug models as regression tests (`personal/p8-plan.md` Part 2): the checker on each bug's
hand-written PTX model, tests/bugmodels/<id>.<version>.ptx, gives exactly the record's predicted
cells (this is what makes the frozen prediction "the checker on the model"), every record is
consistent (corpus/bugs/_schema.check_bug), and every model assembles with ptxas.

One test per bug id; a record whose models are not all written yet is skipped with the reason.
"""
import pathlib
import re
import shutil
import subprocess

import pytest

from corpus.bugs._schema import check_bug
from fencecut import fixdiff

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUGS = ROOT / "corpus" / "bugs"
MODELS = ROOT / "tests" / "bugmodels"
IDS = sorted(p.stem for p in BUGS.glob("*.py") if not p.name.startswith("_"))


def record(bug_id):
    from corpus.build_bugs import load_bugs
    try:
        return load_bugs([bug_id])[bug_id].BUG
    except SystemExit as err:              # load_bugs reports a bad record this way
        pytest.fail(f"{bug_id}: {err}")


def models(bug):
    """{version: model path} when every version has a model, else skip."""
    files = {v.name: MODELS / f"{bug.id}.{v.name}.ptx" for v in bug.versions}
    missing = [v for v, p in files.items() if not p.exists()]
    if missing:
        pytest.skip(f"{bug.id}: no model for {', '.join(missing)}")
    return files


@pytest.mark.parametrize("bug_id", IDS)
def test_record_is_consistent(bug_id):
    assert check_bug(record(bug_id)) == []


@pytest.mark.parametrize("bug_id", IDS)
def test_model_cells_equal_the_prediction(bug_id):
    bug = record(bug_id)
    files = models(bug)
    s = fixdiff.score(bug, files)
    observed = {}
    for r in s.sites:
        observed.setdefault(r.site, {})[r.version] = r.cells
    assert observed == bug.predicted, "\n".join(
        f"{d['site']}/{d['version']}/{d['reading']}: predicted {d['predicted']}, observed {d['observed']}"
        for d in s.agreement["disagreements"]) or "predicted does not cover every site and version"


needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not on PATH")


@needs_ptxas
@pytest.mark.parametrize("bug_id", IDS)
def test_models_assemble(bug_id, tmp_path):
    bug = record(bug_id)
    for version, path in models(bug).items():
        m = re.search(r"^\s*\.target\s+(\w+)", path.read_text(), re.M)
        assert m, f"{path.name}: no .target"
        res = subprocess.run(["ptxas", f"-arch={m.group(1)}", "-c", "-o", str(tmp_path / f"{version}.o"),
                              str(path)], capture_output=True, text=True)
        assert res.returncode == 0, f"{path.name}: {res.stderr[-2000:]}"
