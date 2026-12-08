"""Fix-differential scoring (P8 Part 4, `fencecut/fixdiff.py`): site cells, the ordinal and predicate
methods, the changed set, and the pair gates, on hand-written PTX with `.loc` / `.file` lines.

Every kernel here is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble).
The shapes are the plan's (`personal/p8-plan.md`): torchao #4278's moved fence (all threads store,
then the barrier, then the fence; thread 0 issues a TMA store), a fix that adds a non-fence
instruction (the predicate method), inlined helpers, TileLang venv paths and a cluster source.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess

import pytest

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version, check_bug
from fencecut import fixdiff

ROOT = pathlib.Path(__file__).resolve().parents[1]

KERN = "/stage/bugs/demo/src/kern.cu"
PTX_CUH = "/stage/bugs/demo/src/ptx.cuh"
VENV = "/r/third_party/venvs/tilelang-{v}/lib/python3.12/site-packages/tilelang/src/tl_templates/cuda/copy_sm90.h"

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tsetp.eq.u32 %p1, %r1, 0;
"""

SNIPPETS: dict[str, str] = {}


def at(line, instr, file=1):
    """`instr` at source line `line` of file `file` (no inlining)."""
    return [f".loc\t{file} {line} 1", instr]


def inlined(outer, inner_line, instr, inner_file=2):
    """`instr` in a helper (inner_file:inner_line) inlined at kern.cu:outer."""
    return [f".loc\t1 {outer} 5",
            f".loc\t{inner_file} {inner_line} 3, function_name $L__info_string0, inlined_at 1 {outer} 5",
            instr]


def module(entries, files=None, target="sm_90a"):
    """A module with one .entry per item of `entries` (name -> body: strings or lists of strings;
    labels end with ':'), each HEAD then its body, then the .file table and a .debug_str section."""
    funcs = []
    for name, body in entries.items():
        flat = []
        for item in body:
            flat.extend(item if isinstance(item, list) else [item])
        text = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in flat if l)
        funcs.append(f".visible .entry {name}(\n\t.param .u64 k_in,\n\t.param .u64 k_out\n)\n"
                     f"{{\n{HEAD}{text}}}\n")
    table = "".join(f'\t.file\t{n} "{p}"\n' for n, p in (files or {1: KERN, 2: PTX_CUH}).items())
    return (f".version 8.5\n.target {target}\n.address_size 64\n\n"
            ".shared .align 128 .b8 buf[256];\n.shared .align 8 .b64 bar;\n\n"
            + "".join(funcs) + table
            + "\t.section\t.debug_str\n\t{\n$L__info_string0:\n.b8 104,101,108,112,101,114,0\n\t}\n")


def kernel(body, **kw):
    return module({"k": body}, **kw)


def snippet(name, body, **kw):
    SNIPPETS[name] = kernel(body, **kw)


@pytest.fixture()
def write(tmp_path):
    def _write(name):
        p = tmp_path / f"{name}.ptx"
        p.write_text(SNIPPETS[name])
        return p
    return _write


ST = "st.shared.u32 [%r2], %r1;"
FENCE = "fence.proxy.async.shared::cta;"
BAR = "bar.sync 0;"
STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
STORE2 = "cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r2], %r4;"
OP_ST, OP_STORE = ("st.shared",), ("cp.async.bulk.global.shared::cta",)


def m(path="kern.cu", lines=(), ops=()):
    return Matcher(ops=tuple(ops), locs=(Loc(path, tuple(lines)),) if lines else ())


def bug(sites, predicted=None, changed=(), versions=("before", "after"), fix_satisfies=None):
    vs = tuple(Version(n, "upstream", "bug" if i == 0 else "merged", repo="demo/demo", sha="0" * 40)
               for i, n in enumerate(versions))
    return Bug(id="demo", title="demo", tier="A", split="dev", kind="kernel", lang="CUDA C++",
               links=(), shape="demo", archs=("sm_90a",), versions=vs, sites=tuple(sites),
               predicted=predicted or {}, changed=tuple(changed),
               fix_satisfies=fix_satisfies or {})


def cells(u):
    """'RSID' letters -> a cell dict ('U' / 'c' per reading, in READINGS + defensive order)."""
    return dict(zip(("relaxed", "strict", "issuer", "defensive"), u))


# ---- 1. torchao #4278: the fence moves from after the barrier to before it (ordinal method)

def moved(fence_first, second_store=False):
    """All threads store (:10); barrier and fence (:11/:12, swapped by the fix); thread 0 stores
    the tile with TMA (:14) and, with `second_store`, once more (:16)."""
    sync = [at(11, FENCE), at(12, BAR)] if fence_first else [at(11, BAR), at(12, FENCE)]
    return [at(10, ST), *sync, "@!%p1 bra DONE;", at(14, STORE),
            *([at(16, STORE2)] if second_store else []), "DONE:", "ret;"]


snippet("moved.before", moved(False))
snippet("moved.after", moved(True))
snippet("moved2.before", moved(False, second_store=True))
snippet("moved2.after", moved(True, second_store=True))

TORCHAO_SITE = Site("tile", source={"before": m(lines=(10,), ops=OP_ST), "after": m(lines=(10,), ops=OP_ST)},
                    sink={"before": m(lines=(14,)), "after": m(lines=(14,))},
                    release={"before": m(lines=(11,)), "after": m(lines=(12,))})
TORCHAO_PREDICTED = {"tile": {"before": cells("cUcU"), "after": cells("ccUU")}}


def test_moved_fence_is_ordinal_and_flips_strict_and_issuer(write):
    b = bug([TORCHAO_SITE], TORCHAO_PREDICTED, fix_satisfies={"after": ("strict",)})
    assert check_bug(b) == []
    files = {"before": write("moved.before"), "after": write("moved.after")}
    assert fixdiff.strip_equal(files["before"], files["after"])
    s = fixdiff.score(b, files)
    assert s.method == {"after": "ordinal"}
    assert s.cell("tile", "before") == cells("cUcU")
    assert s.cell("tile", "after") == cells("ccUU")
    assert s.agreement == {"cells": (6, 6), "disagreements": []}
    assert s.detection == {"relaxed": None, "strict": True, "issuer": None, "defensive": True}
    assert s.fix_acceptance == {"after": {"strict": True}}
    # the strict hand-off disappears, the issuer finding appears; both are the site's own
    got = {(c.reading, c.kind, c.direction, c.in_site, c.predicted) for c in s.changed}
    assert got == {("strict", "handoff", "disappears", True, False),
                   ("issuer", "issuer", "appears", True, False)}
    assert s.background == {"relaxed": 0, "strict": 0, "issuer": 0}
    assert "bar.sync" in s.sites[0].witness["strict"]


def test_disagreement_is_listed(write):
    wrong = {"tile": {"before": cells("UUcU"), "after": cells("ccUU")}}
    s = fixdiff.score(bug([TORCHAO_SITE], wrong), {"before": write("moved.before"), "after": write("moved.after")})
    assert s.agreement["cells"] == (5, 6)
    assert s.agreement["disagreements"] == [{"site": "tile", "version": "before", "reading": "relaxed",
                                             "predicted": "U", "observed": "c"}]
    assert s.detection["relaxed"] is False


# ---- 2. the Strict cell is anchored at the release line

def test_strict_handoff_is_matched_at_its_release(write):
    files = {"before": write("moved.before")}
    wrong_release = Site("tile", source=TORCHAO_SITE.source, sink=TORCHAO_SITE.sink,
                         release={"before": m(lines=(14,)), "after": m(lines=(14,))})
    no_release = Site("tile", source=TORCHAO_SITE.source, sink=TORCHAO_SITE.sink)
    right, wrong, none = (fixdiff.site_cells(bug([s]), files)[0]
                          for s in (TORCHAO_SITE, wrong_release, no_release))
    assert right.cells["strict"] == "U" and right.notes == []
    assert wrong.cells["strict"] == "c"                  # the sink line is not the hand-off
    assert none.cells["strict"] == "c" and none.notes == [fixdiff.NO_RELEASE]


# ---- 3. a line shift and a non-fence change (an added cp.async.wait_all): the predicate method

snippet("shift.before", [at(10, ST), at(11, BAR), "@!%p1 bra DONE;", at(13, STORE), "DONE:", "ret;"])
snippet("shift.after", [at(10, ST), at(11, "cp.async.wait_all;"), at(12, FENCE), at(13, BAR),
                        "@!%p1 bra DONE;", at(15, STORE), "DONE:", "ret;"])


def test_line_shift_with_added_wait_uses_the_predicate_method(write):
    site = Site("q", source={"before": m(lines=(10,)), "after": m(lines=(10,))},
                sink={"before": m(lines=(13,)), "after": m(lines=(15,))},
                release={"before": m(lines=(11,)), "after": m(lines=(13,))})
    b = bug([site], {"q": {"before": cells("UUUU"), "after": cells("ccUU")}},
            fix_satisfies={"after": ("relaxed", "strict")})
    files = {"before": write("shift.before"), "after": write("shift.after")}
    assert not fixdiff.strip_equal(files["before"], files["after"])
    s = fixdiff.score(b, files)
    assert s.method == {"after": "predicate"}
    assert s.agreement["cells"] == (6, 6)
    assert s.fix_acceptance == {"after": {"relaxed": True, "strict": True}}
    assert s.changed and all(c.in_site for c in s.changed)
    gone = {(c.reading, c.direction) for c in s.changed}
    assert {("relaxed", "disappears"), ("strict", "disappears")} <= gone


# ---- 4. a match only in an outer inlining frame (the access is in a helper)

snippet("inlined", [inlined(20, 40, ST), at(21, BAR), "@!%p1 bra DONE;",
                    inlined(23, 116, STORE), "DONE:", "ret;"])


def test_outer_frame_match(write):
    files = {"before": write("inlined")}
    outer = Site("s", source={"before": m(lines=(20,))}, sink={"before": m(lines=(23,))},
                 release={"before": m(lines=(21,))})
    inner = Site("s", source={"before": m("ptx.cuh", (40,))}, sink={"before": m("src/ptx.cuh", (116,))},
                 release={"before": m(lines=(21,))})
    wrong_file = Site("s", source={"before": m("x.cuh", (40,))}, sink={"before": m(lines=(23,))})
    b = lambda s: bug([s], versions=("before",))
    assert fixdiff.site_cells(b(outer), files)[0].cells == cells("UUUU")
    assert fixdiff.site_cells(b(inner), files)[0].cells == cells("UUUU")
    assert fixdiff.site_cells(b(wrong_file), files)[0].cells == cells("cccc")


def test_path_suffix_is_on_whole_components():
    assert fixdiff.path_suffix_match("/x/a/b.cu", "a/b.cu")
    assert fixdiff.path_suffix_match("/x/a/b.cu", "./a/b.cu")
    assert not fixdiff.path_suffix_match("/x/aa/b.cu", "a/b.cu")
    assert not fixdiff.path_suffix_match("/x/a/b.cu", "")


# ---- 5. TileLang: the venv prefix differs between versions (0.1.14 -> 0.1.15)

def tilelang(fixed):
    """The access and the TMA store are in a template header (file 2, in the venv) inlined into
    the generated kernel (file 1); a second, unrelated store -> store stays in both versions. The
    newer compiler also emits one more instruction (so the two are not strip-equal)."""
    return [inlined(30, 200, ST), at(31, BAR), "@!%p1 bra DONE;",
            *([at(32, "mov.u32 %r10, 1;"), at(32, FENCE)] if fixed else []), inlined(33, 250, STORE),
            at(34, "st.shared.u32 [%r2+128], %r1;"), at(35, STORE2), "DONE:", "ret;"]


GENERATED = "/stage/bugs/a1/kernel.cu"         # same-path staging (plan D6)
V14 = {1: GENERATED, 2: VENV.format(v="0.1.14")}
V15 = {1: GENERATED, 2: VENV.format(v="0.1.15")}
snippet("tl.before", tilelang(False), files=V14)
snippet("tl.after", tilelang(True), files=V15)


def test_tilelang_venv_paths_match_by_suffix(write):
    hdr = "tl_templates/cuda/copy_sm90.h"
    site = Site("epi", source={"before": m(hdr, (200,)), "after": m(hdr, (200,))},
                sink={"before": m(hdr, (250,)), "after": m(hdr, (250,))},
                release={"before": m("kernel.cu", (31,)), "after": m("kernel.cu", (31,))})
    b = bug([site], {"epi": {"before": cells("UUUU"), "after": cells("cUcU")}}, versions=("before", "after"))
    files = {"before": write("tl.before"), "after": write("tl.after")}
    s = fixdiff.score(b, files)
    assert s.method == {"after": "predicate"}
    assert s.agreement["cells"] == (6, 6), s.agreement
    # the fence also cuts the site's store (:30) from the second TMA store (:35): extras, each
    # only the source that went away (the untouched :34 -> :35 is not listed as new)
    extras = [c for c in s.changed if not c.in_site]
    assert extras and all(c.direction == "disappears" and c.target.endswith("kernel.cu:35")
                          and c.sources == ["st.shared.u32 bugs/a1/kernel.cu:30"] for c in extras)
    assert not [c for c in s.changed if c.direction == "appears"]
    assert s.background["strict"] == 2                  # :30 -> bar :31 and :34 -> :35, in both
    gates = fixdiff.pair_gates(b, files)
    assert gates["ok"] and gates["site_lines_found"] == {"epi": {"before": True, "after": True}}


def test_user_frame_key_strips_the_venv_and_skips_library_frames(write):
    ff = fixdiff.scan_file(write("tl.before"))
    ef = ff.entries["k"]
    st = ef.ops.index("st.shared.u32")
    assert fixdiff.user_frame_key(ef, st) == ("bugs/a1/kernel.cu", 30)   # outermost non-library frame
    assert fixdiff.describe(ef, st) == "st.shared.u32 bugs/a1/kernel.cu:30"
    assert fixdiff.norm_path(VENV.format(v="0.1.14")) == "tilelang/src/tl_templates/cuda/copy_sm90.h"


# ---- 6, 7. an unpredicted extra, and a Change that predicts an appearing Issuer finding

def test_extra_issuer_finding_is_unpredicted_unless_a_change_names_it(write):
    files = {"before": write("moved2.before"), "after": write("moved2.after")}
    second = Change("issuer", "appears", "after", target=m(lines=(16,)), source=m(lines=(10,)),
                    note="the second TMA store loses its issuer fence too")
    for changes, predicted in (((), False), ((second,), True)):
        s = fixdiff.score(bug([TORCHAO_SITE], TORCHAO_PREDICTED, changed=changes), files)
        assert s.agreement["cells"] == (6, 6)
        extra = [c for c in s.changed if not c.in_site]
        assert [(c.reading, c.direction, c.target, c.predicted) for c in extra] == [
            ("issuer", "appears", "cp.async.bulk.global.shared::cta.bulk_group demo/src/kern.cu:16", predicted)]
        site_items = [c for c in s.changed if c.in_site]
        assert site_items and not any(c.predicted for c in site_items)


def test_change_direction_and_reading_must_agree(write):
    files = {"before": write("moved2.before"), "after": write("moved2.after")}
    for wrong in (Change("issuer", "disappears", "after", target=m(lines=(16,))),
                  Change("strict", "appears", "after", target=m(lines=(16,))),
                  Change("issuer", "appears", "after", target=m(lines=(14,)))):
        s = fixdiff.score(bug([TORCHAO_SITE], TORCHAO_PREDICTED, changed=(wrong,)), files)
        assert not [c for c in s.changed if not c.in_site and c.predicted]


# ---- 8. out-of-model: a cluster source (a mapa'd address) is scored on cluster scope

MAPA = ["mov.u32 %r7, 1;", "mapa.shared::cluster.u32 %r9, %r2, %r7;"]
snippet("cluster", [*MAPA, at(50, "st.shared::cluster.u32 [%r9], %r1;"), at(51, "barrier.cluster.arrive;"),
                    at(52, "barrier.cluster.wait;"), "@!%p1 bra DONE;", at(54, STORE), "DONE:", "ret;"])


def test_out_of_model_site_uses_cluster_scope(write):
    files = {"before": write("cluster")}
    kw = dict(source={"before": m(lines=(50,))}, sink={"before": m(lines=(54,))},
              release={"before": m(lines=(51,))})
    remote = Site("remote", expected_class="out-of-model", **kw)
    local = Site("remote", **kw)
    b = lambda s: bug([s], versions=("before",))
    out_of_model = fixdiff.site_cells(b(remote), files)[0].cells
    assert out_of_model["relaxed"] == "U" and out_of_model["defensive"] == "U"
    assert fixdiff.site_cells(b(local), files)[0].cells == cells("cccc")


# ---- entries, strip-equal, gates

SNIPPETS["two_entries"] = module({"k": moved(False), "other": moved(True)})


def test_site_entry_selects_the_kernel(tmp_path):
    p = tmp_path / "two.ptx"
    p.write_text(SNIPPETS["two_entries"])
    ff = fixdiff.check_file(p)
    assert sorted(ff.entries) == ["k", "other"]
    assert sorted(fixdiff.check_file(p, "oth").entries) == ["other"]
    site = lambda e: Site("tile", source={"before": m(lines=(10,))}, sink={"before": m(lines=(14,))},
                          release={"before": m(lines=(11, 12))}, entry=e)
    b = lambda e: bug([site(e)], versions=("before",))
    assert fixdiff.site_cells(b("k"), {"before": p})[0].cells == cells("cUcU")
    assert fixdiff.site_cells(b("other"), {"before": p})[0].cells == cells("ccUU")


def test_strip_equal_is_false_when_registers_are_renumbered(tmp_path):
    a, b = tmp_path / "a.ptx", tmp_path / "b.ptx"
    a.write_text(SNIPPETS["moved.before"])
    b.write_text(SNIPPETS["moved.before"].replace("st.shared.u32 [%r2], %r1;", "st.shared.u32 [%r2], %r3;"))
    assert fixdiff.strip_equal(a, a)
    assert not fixdiff.strip_equal(a, b)


def test_pair_gates_report_lines_the_frames_do_not_reach(write):
    files = {"before": write("moved.before"), "after": write("moved.after")}
    good = fixdiff.pair_gates(bug([TORCHAO_SITE]), files)
    assert good == {"ok": True, "problems": [], "method": {"after": "ordinal"},
                    "site_lines_found": {"tile": {"before": True, "after": True}}}
    lost = Site("tile", source={"before": m("other.cu", (10,)), "after": m(lines=(10,))},
                sink={"before": m(lines=(14,), ops=("wgmma",)), "after": m(lines=(14,))})
    bad = fixdiff.pair_gates(bug([lost]), files)
    assert not bad["ok"] and bad["site_lines_found"] == {"tile": {"before": False, "after": True}}
    assert any("frame chain does not reach" in p for p in bad["problems"])
    assert any("on no wgmma instruction" in p for p in bad["problems"])


# ---- eval/bugcorpus.py on a demo record (models only, and --repair)

def load_eval():
    spec = importlib.util.spec_from_file_location("bugcorpus", ROOT / "eval" / "bugcorpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_report_and_repair_on_models(tmp_path):
    ev = load_eval()
    models = tmp_path / "models"
    models.mkdir()
    for v in ("before", "after"):
        (models / f"demo.{v}.ptx").write_text(SNIPPETS[f"moved2.{v}"])
    b = bug([TORCHAO_SITE], TORCHAO_PREDICTED, fix_satisfies={"after": ("strict",)})
    result = ev.evaluate({"demo": b}, built=tmp_path / "none", models=models, use_models=True,
                         repair=True, work=tmp_path / "work", frozen=False)
    out = tmp_path / "out"
    ev.write_reports(result, {"demo": b}, out)
    data = json.loads((out.with_suffix(".json")).read_text())
    (row,) = data["bugs"]
    assert row["bug"] == "demo" and row["source"] == "model"
    assert row["agreement"] == [6, 6]
    assert data["summary"] == {} or not data["summary"]["recall"]   # model rows stay out of the headline
    assert data["summary_models"]["differential"]
    rep = row["repair"]
    assert rep["moved_fence"] is True
    assert {r["mode"] for r in rep["runs"]} == {"relaxed", "strict", "defensive", "optimize-strict"}
    strict = next(r for r in rep["runs"] if r["mode"] == "strict")
    assert strict["added"] >= 1 and strict["clean_at_site"]["strict"] is True
    assert rep["maintainers"]["after"]["fences"] == 1
    assert rep["maintainers"]["after"]["clean_at_site"] == {"relaxed": True, "strict": True,
                                                             "issuer": False, "defensive": False}
    md = out.with_suffix(".md").read_text()
    assert "## demo" in md and "Detection" in md and "Repair vs the maintainers" in md


# ---- every snippet assembles

needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not on PATH")


@needs_ptxas
@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippets_assemble(name, tmp_path):
    text = SNIPPETS[name]
    arch = "sm_100a" if ".target sm_100a" in text else "sm_90a"
    src = tmp_path / "k.ptx"
    src.write_text(text)
    res = subprocess.run(["ptxas", f"-arch={arch}", "-c", "-o", str(tmp_path / "k.o"), str(src)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
