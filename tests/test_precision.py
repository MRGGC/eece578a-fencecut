"""eval/precision.py (P8 precision on the current corpus): site-group keys, op families, the frame
rule, the coverage gate and the precision arithmetic. Fabricated checker rows; no corpus needed
except for the last test, which is skipped without results/known-bugs-checker.jsonl."""
import copy
import importlib.util
import json
import pathlib
from collections import Counter

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("precision", ROOT / "eval/precision.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


# ------------------------------------------------------------------------------------ fixtures

def _row(file, entry, findings, instrs, source_sets):
    return {"file": file, "entry": entry, "findings": findings, "instrs": instrs,
            "source_sets": source_sets}


def _finding(reading, target, sources, cls="r->async-w", kind="pair", tags=(), scope="cta", layer="sync",
             pairs=None):
    return {"reading": reading, "kind": kind, "cls": cls, "layer": layer, "scope": scope,
            "target": target, "sources": sources, "n_sources": None, "tags": list(tags),
            "via": None, "first_source": None, "triage": "", "witness": []}


INSTRS = {
    "10": {"op": "ld.shared.u32", "where": "include/cute/arch/copy.hpp:59", "tier": 1,
           "frames": ["include/cute/arch/copy.hpp:59", "examples/77_blackwell_fmha/collective/m.hpp:1208",
                      "examples/77_blackwell_fmha/kernel/k.hpp:500"]},
    "11": {"op": "ldmatrix.sync.aligned.m8n8.x4.shared.b16", "where": "x.hpp:3", "tier": 2,
           "frames": ["include/cute/arch/copy_sm75.hpp:192", "examples/77_blackwell_fmha/collective/m.hpp:900"]},
    "20": {"op": "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes", "where": "t",
           "frames": ["include/cute/arch/copy_sm90_tma.hpp:100", "examples/77_blackwell_fmha/collective/l.hpp:251"]},
    "21": {"op": "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16", "where": "w",
           "frames": ["include/cute/arch/mma_sm90_gmma.hpp:10", "include/cutlass/gemm/collective/c.hpp:421"]},
}


def _jsonl(tmp_path, rows, name="checker.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


FILE = "corpus/out/cutlass/cutlass_ex77.sm_100a.ptx"


def _rows():
    return [_row(FILE, "kA", [_finding("relaxed", 20, 0), _finding("relaxed", 21, 0, cls="w->async-r"),
                              _finding("strict", 20, 1), _finding("relaxed", 20, 0, scope="cluster")],
                 INSTRS, [[10, 11], [10, 11]]),
            _row(FILE, "kB", [_finding("relaxed", 20, 0, tags=("one-location-only",))], INSTRS, [[10]])]


def _record(key, cat="fp-disjoint", **kw):
    rec = {"key": P.key_dict(key), "key_str": P.key_str(key), "block": "current", "category": cat,
           "reason": "r", "source": "s", "checked_by": "c", "hw_window": "no"}
    if cat in P.FP_CATEGORIES:
        rec["cause"] = "other"
    if cat == "model-only":
        rec["model_only_reason"] = "other"
    rec.update(kw)
    return rec


# ----------------------------------------------------------------------------------- the frame rule

def test_frame_rule_skips_library_frames():
    fr = ["include/cute/arch/copy.hpp:59", "include/cutlass/arch/barrier.h:10",
          "examples/77_blackwell_fmha/collective/m.hpp:1208", "examples/77_blackwell_fmha/kernel/k.hpp:500"]
    assert P.first_user_frame(fr, "cutlass") == "cutlass/examples/77_blackwell_fmha/collective/m.hpp:1208"


def test_frame_rule_cutlass_collectives_are_user_code_only_for_cutlass():
    fr = ["include/cute/arch/copy.hpp:59", "include/cutlass/gemm/collective/c.hpp:421",
          "examples/55/main.cu:9"]
    assert P.first_user_frame(fr, "cutlass") == "cutlass/include/cutlass/gemm/collective/c.hpp:421"
    # for another code base the CUTLASS collective is library code
    assert P.first_user_frame(fr, "fa3") == "cutlass/examples/55/main.cu:9"


def test_frame_rule_all_library_takes_outermost_and_empty_is_empty():
    fr = ["include/cute/arch/copy.hpp:59", "include/cute/algorithm/copy.hpp:200"]
    assert P.first_user_frame(fr, "cutlass") == "cutlass/include/cute/algorithm/copy.hpp:200"
    assert P.first_user_frame([], "cutlass") == ""
    assert P.first_user_frame(["", ""], "cutlass") == ""


def test_frame_rule_other_libraries():
    assert P.first_user_frame(["/usr/local/cuda/include/cuda_fp16.hpp:1", "corpus/out/tilelang/fa.cu:100"],
                              "tilelang") == "corpus/out/tilelang/fa.cu:100"
    assert P.first_user_frame(["3rdparty/tvm/../tl_templates/cuda/copy.h:5", "corpus/out/tilelang/fa.cu:7"],
                              "tilelang") == "corpus/out/tilelang/fa.cu:7"
    assert P.first_user_frame(["thunderkittens/include/ops/warp.cuh:3", "thunderkittens/kernels/rotary/rotary.cu:80"],
                              "thunderkittens") == "thunderkittens/kernels/rotary/rotary.cu:80"
    dg = "deepgemm/deep_gemm/include/deep_gemm/"
    assert P.first_user_frame([dg + "common/utils.cuh:2", dg + "impls/sm90_fp8_gemm_1d2d.cuh:286"],
                              "deepgemm") == dg + "impls/sm90_fp8_gemm_1d2d.cuh:286"
    assert P.first_user_frame(["flash-attention/hopper/utils.h:9", "flash-attention/hopper/epilogue_fwd.hpp:258"],
                              "fa3") == "flash-attention/hopper/epilogue_fwd.hpp:258"


def test_canon_path_is_root_independent():
    a = P.canon_frame("third_party/cutlass/include/cute/arch/copy.hpp:59")
    b = P.canon_frame("include/cute/arch/copy.hpp:59")
    c = P.canon_frame("cutlass/include/cute/x/../arch/copy.hpp:59")
    assert a == b == c == "cutlass/include/cute/arch/copy.hpp:59"


# ------------------------------------------------------------------------------------ op families

@pytest.mark.parametrize("op,fam", [
    ("st.shared.u32", "st"), ("stmatrix.sync.aligned.x4.m8n8.shared.b16", "st"),
    ("ld.shared.v4.u32", "ld"), ("ldmatrix.sync.aligned.m8n8.x4.shared.b16", "ld"),
    ("cp.async.cg.shared.global", "cp.async"), ("cp.async.mbarrier.arrive.noinc.shared.b64", "cp.async"),
    ("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32", "tmem_alloc"),
    ("atom.shared.add.u32", "atom"), ("red.shared.add.u32", "atom"),
])
def test_source_family(op, fam):
    assert P.source_family(op) == fam


@pytest.mark.parametrize("op,fam", [
    ("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes", "tma_load"),
    ("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group", "tma_store"),
    ("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes", "bulk"),
    ("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group", "bulk"),
    ("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16", "wgmma"),
    ("tcgen05.mma.cta_group::1.kind::f16", "tcgen05"), ("tcgen05.cp.cta_group::1.128x256b", "tcgen05"),
    ("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128", "clc"),
    # releases (strict / handoff targets)
    ("bar.sync", "bar.sync"), ("barrier.sync.aligned", "bar.sync"), ("bar.arrive", "bar.arrive"),
    ("bar.warp.sync", "bar.warp"), ("mbarrier.arrive.shared::cta.b64", "mbarrier.arrive"),
    ("cp.async.mbarrier.arrive.noinc.shared.b64", "cp.async.mbarrier.arrive"),
    ("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64", "tcgen05.commit"),
    # not sinks: prefetch, commit/wait groups
    ("cp.async.bulk.prefetch.tensor.2d.L2.global", "cp.async"),
    ("cp.async.bulk.commit_group", "cp.async"),
])
def test_sink_family(op, fam):
    assert P.sink_family(op) == fam


# ------------------------------------------------------------------------------------------- keys

def test_codebase_of_file():
    assert P.codebase("corpus/out/cutlass/x.ptx") == "cutlass"
    assert P.codebase("/abs/corpus/out/bughunt/tk_rotary.sm_90a.ptx") == "thunderkittens"
    assert P.codebase("corpus/out/bughunt/deepgemm_fp8.sm_90a.ptx") == "deepgemm"
    assert P.codebase("corpus/out/bughunt/fa3_fwd.sm_90a.ptx") == "fa3"
    assert P.codebase("corpus/out/bugs/b07/after.ptx") == "bug:b07"
    assert P.codebase("corpus/out/litmus/x.ptx") is None


def test_groups_and_key(tmp_path):
    groups = P.site_groups(_jsonl(tmp_path, _rows()))
    keys = {P.key_str(k) for k in groups}
    src = "ld@cutlass/examples/77_blackwell_fmha/collective/m.hpp:1208"
    tl = "tma_load@cutlass/examples/77_blackwell_fmha/collective/l.hpp:251"
    assert keys == {
        f"cutlass|relaxed|pair|r->async-w|{src}|{tl}",
        f"cutlass|relaxed|pair|w->async-r|{src}|wgmma@cutlass/include/cutlass/gemm/collective/c.hpp:421",
        # strict keeps only tier-2 sources: the ldmatrix, with its own frame
        f"cutlass|strict|pair|r->async-w|ld@cutlass/examples/77_blackwell_fmha/collective/m.hpp:900|{tl}",
        f"cutlass|relaxed|pair|r->async-w|{src}|{tl}|one-location-only",
    }  # the cluster-scope finding is not grouped
    k = next(k for k in groups if P.key_str(k) == f"cutlass|relaxed|pair|r->async-w|{src}|{tl}")
    assert groups[k]["findings"] == 1 and len(groups[k]["entries"]) == 1
    assert P.key_of_record({"key": P.key_dict(k)}) == k


def test_key_is_deterministic(tmp_path):
    rows = _rows()
    a = P.site_groups(_jsonl(tmp_path, rows, "a.jsonl"))
    # same findings, entries in reverse order and a different layer/hint tags/line: same keys and counts
    rows2 = copy.deepcopy(rows[::-1])
    for r in rows2:
        for f in r["findings"]:
            f["layer"] = "po"
            f["tags"] = f["tags"] + ["hardware-window?"]
    b = P.site_groups(_jsonl(tmp_path, rows2, "b.jsonl"))
    assert set(a) == set(b)
    assert all(a[k]["findings"] == b[k]["findings"] and a[k]["pairs"] == b[k]["pairs"] for k in a)
    assert sorted(map(P.key_str, a)) == sorted(map(P.key_str, P.site_groups(_jsonl(tmp_path, rows, "c.jsonl"))))


# ---------------------------------------------------------------------------------- coverage gate

def test_coverage_gate(tmp_path):
    jsonl = _jsonl(tmp_path, _rows())
    groups = P.site_groups(jsonl)
    recs = [_record(k, "one-location" if k[8] else "fp-disjoint") for k in groups]
    tri = tmp_path / "t.json"
    tri.write_text(json.dumps(recs))
    assert P.run_check(jsonl, tri) == 0

    # a missing record fails
    tri.write_text(json.dumps(recs[1:]))
    assert P.coverage(groups, recs[1:])["missing"] == [next(iter(groups))]
    assert P.run_check(jsonl, tri) == 1

    # an orphan record fails
    orphan = _record(("cutlass", "relaxed", "pair", "r->async-w", "ld", "x.hpp:1", "tma_load", "y.hpp:2", False))
    tri.write_text(json.dumps(recs + [orphan]))
    assert len(P.coverage(groups, recs + [orphan])["orphans"]) == 1
    assert P.run_check(jsonl, tri) == 1

    # a duplicate fails; a record of the other block is neither missing nor orphan here
    tri.write_text(json.dumps(recs + [recs[0]]))
    assert P.run_check(jsonl, tri) == 1
    other = dict(orphan, block="after-builds")
    tri.write_text(json.dumps(recs + [other]))
    assert P.run_check(jsonl, tri) == 0


def test_record_validation():
    k1 = ("triton", "relaxed", "pair", "r->async-w", "ld", "a.py:1", "tma_load", "a.py:2", True)
    assert P.validate_record(_record(k1, "one-location")) == []
    assert P.validate_record(_record(k1, "candidate"))            # one-location-only must be an FP
    k0 = k1[:-1] + (False,)
    assert P.validate_record(_record(k0, "model-only")) == []
    assert P.validate_record(_record(k0, "model-only", model_only_reason="vibes"))
    assert P.validate_record(_record(k0, "fp-infeasible", cause="nope"))
    assert P.validate_record(_record(k0, "candidate", hw_window="maybe"))
    assert P.validate_record(_record(k0, "bogus"))
    assert P.validate_record(dict(_record(k0), reason=""))


# --------------------------------------------------------------------------- precision arithmetic

def test_precision_arithmetic():
    c = Counter({"candidate": 2, "known-issue": 1, "model-only": 3, "fp-disjoint": 5, "fp-infeasible": 1,
                 "fenced-on-route": 1, "unresolved-sync": 1, "one-location": 2, "out-of-model": 7})
    p = P.precision(c)
    assert (p["real"], p["bug"], p["fp"], p["denominator"], p["out_of_model"]) == (6, 3, 10, 16, 7)
    assert p["text_level"] == pytest.approx(6 / 16)
    assert p["bug_level"] == pytest.approx(3 / 16)
    empty = P.precision(Counter())
    assert empty["text_level"] is None and empty["bug_level"] is None


def test_precision_out_of_model_is_apart():
    a = P.precision(Counter({"candidate": 1, "fp-disjoint": 1}))
    b = P.precision(Counter({"candidate": 1, "fp-disjoint": 1, "out-of-model": 50}))
    assert a["text_level"] == b["text_level"] == 0.5


# ------------------------------------------------------------------------------- the real triage

@pytest.mark.skipif(not (P.JSONL.exists() and P.TRIAGE.exists()), reason="P8 outputs not present")
def test_real_triage_passes_gate():
    cov = P.coverage(P.site_groups(), P.load_triage())
    assert not (cov["missing"] or cov["orphans"] or cov["duplicates"] or cov["invalid"])


# --------------------------------------------------------------------------- after-builds block

def test_site_marks_split_background_from_bug_sites(tmp_path):
    """A marked finding (fixdiff places it in a bug site) leaves the background ("drop") and is all
    that "only" keeps; unmarked findings of the same file stay in the background."""
    f = "corpus/out/bugs/h9_demo/after.sm_90a.ptx"
    rows = [_row(f, "k", [_finding("relaxed", 20, 0), _finding("relaxed", 21, 1, cls="w->async-r")],
                 INSTRS, [[10], [11]])]
    jsonl = _jsonl(tmp_path, rows)
    marks = {f: {"k": {"0": ["site_a"]}}}
    allg = P.site_groups(jsonl, marks)
    drop = P.site_groups(jsonl, marks, "drop")
    only = P.site_groups(jsonl, marks, "only")
    assert len(allg) == 2 and len(drop) == 1 and len(only) == 1
    assert set(drop) | set(only) == set(allg)
    assert next(iter(only.values()))["bug_sites"] == {"site_a"}
    assert all(k[0] == "bug:h9_demo" for k in allg)
    assert P._bug_and_version(f) == ("h9_demo", "after")
    assert P._bug_and_version("corpus/out/cutlass/x.ptx") is None


def test_untriaged_only_in_the_after_block():
    k0 = ("bug:h9_demo", "relaxed", "pair", "r->async-w", "ld", "a.cu:1", "tma_load", "a.cu:2", False)
    assert P.validate_record(_record(k0, "untriaged", block="after-builds")) == []
    assert P.validate_record(_record(k0, "untriaged"))           # never in the main block
    assert P.precision(Counter({"untriaged": 3, "candidate": 1}))["denominator"] == 1


@pytest.mark.skipif(not (P.AFTER_JSONL.exists() and P.AFTER_SITES.exists() and P.TRIAGE_AFTER.exists()),
                    reason="after-builds outputs not present")
def test_real_after_triage_passes_gate():
    groups = P.site_groups(P.AFTER_JSONL, P.load_marks(P.AFTER_SITES), "drop")
    cov = P.coverage(groups, P.load_triage(P.TRIAGE_AFTER), "after-builds")
    assert not (cov["missing"] or cov["orphans"] or cov["duplicates"] or cov["invalid"])
