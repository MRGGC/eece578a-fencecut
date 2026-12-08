"""scripts/p6a_build.py: PTX surgery, the delay-flow check, the SASS gates and the job wrapper's gate verdict."""
import gzip
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p6a_build as pb  # noqa: E402

MPA = ROOT / "corpus" / "out" / "litmus" / "mpa.sm_90a.ptx"

FN = """.visible .entry tl_x__none(
\t.param .align 8 .b8 tl_x__none_param_0[128]
)
{
\t.reg .b32 %r<4>;
\tld.param.u64 %rd1, [tl_x__none_param_0+8];
\tst.shared.u32 [%r1], %r2;
\tbar.sync 0;
$L__BB0_1:
\tcp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;
\tbra.uni $L__BB0_1;
\tret;
}"""


def test_rename_and_param_name():
    out = pb.rename(FN, "tl_x__none", "tl_x__none__fc_rr")
    assert out.startswith(".visible .entry tl_x__none__fc_rr(")
    assert "tl_x__none__fc_rr_param_0[128]" in out and "[tl_x__none__fc_rr_param_0+8]" in out
    assert "tl_x__none_param" not in out
    assert pb.param_name(out) == "tl_x__none__fc_rr_param_0"
    with pytest.raises(ValueError):
        pb.rename(FN, "tl_x__other", "y")


def test_normalize_masks_names_labels_and_comments():
    a = pb.rename(FN, "tl_x__none", "tl_x__a").replace("$L__BB0_1", "$L__BB7_3")
    a = a.replace("\tbar.sync 0;", "\t// a comment\n\t/* removed by fencecut: fence.proxy.async.shared::cta; */\n\tbar.sync 0;")
    assert pb.normalize_ptx(a, "tl_x__a") == pb.normalize_ptx(FN, "tl_x__none")


def test_placement_fences_with_acqrel_and_predicated():
    fn_in = FN
    lines = FN.split("\n")
    k = lines.index("\tbar.sync 0;")
    fn_out = "\n".join(lines[:k + 1] + ["\tfence.proxy.async.shared::cta;"] + lines[k + 1:])
    pf = pb.placement_fences(fn_in, fn_out, [])
    assert pf["added"] == [k + 1] and pf["all"] == [k + 1]
    tw = pb.with_acqrel(fn_out, pf["all"])
    assert tw.split("\n")[k + 1] == "\tfence.acq_rel.cta;"
    with pytest.raises(ValueError):
        pb.with_acqrel(fn_out, [k])
    pr = pb.predicated(fn_out, pf["added"])
    assert "\tld.param.u64 %rd_fcp, [tl_x__none_param_0+48];" in pr
    assert "\tsetp.ne.u64 %p_fcp, %rd_fcp, 0;" in pr
    assert "\t@%p_fcp fence.proxy.async.shared::cta;" in pr
    assert "\t.reg .pred %p_fcp;" in pr and "\t.reg .b64 %rd_fcp;" in pr
    # a kept input fence is found through the diff
    pf2 = pb.placement_fences(fn_out, fn_out, [k + 1])
    assert pf2["kept"] == [k + 1] and pf2["added"] == []


@pytest.mark.skipif(not MPA.exists(), reason="corpus litmus PTX not built")
def test_delay_flow_on_mpa():
    t = pb.Texts()
    none = pb.delay_flow(t.fn(MPA, "tl_mpa__none"))
    assert none["ignores"] and none["volatile_loads"] == 3 and none["live_loads"] == 0
    assert none["published_slots"] == ["('_ZN3mpa4smemE', 40)"]
    spin = pb.delay_flow(t.fn(MPA, "tl_mpa__spin_i"))
    assert not spin["ignores"] and spin["live_loads"] == 1


def rows(*texts):
    """SASS rows [text, stall, wr, rd, wait]; a NOP drain waits on every scoreboard (wait mask 0x3f)."""
    return [[t, 1, 7, 7, 0x3F if t == "NOP" else 0] for t in texts]


ARM = rows("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S",
           "UBLKCP.S.G [UR4], [UR6], UR8", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "EXIT")


def test_twin_gate():
    twin = rows("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "MEMBAR.ALL.CTA", "NOP",
                "UBLKCP.S.G [UR4], [UR6], UR8", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "EXIT")
    g = pb.twin_gate(ARM, twin, 1)
    assert g["ok"] and g["neutralized"] == [0] and g["arm_pairs"] == 2
    assert not pb.twin_gate(ARM, twin, 2)["ok"]
    # a soft op moved past a hard op fails
    moved = rows("BAR.SYNC.DEFER_BLOCKING 0x0", "STS [R1], R2", "MEMBAR.ALL.CTA", "NOP",
                 "UBLKCP.S.G [UR4], [UR6], UR8", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "EXIT")
    assert not pb.twin_gate(ARM, moved, 1)["ok"]


def test_pred_gate_and_guard_form():
    pred = rows("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "@!P0 BRA 0x100", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S",
                "UBLKCP.S.G [UR4], [UR6], UR8", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "EXIT")
    assert pb.pred_gate(ARM, pred)["ok"]
    g = pb.guard_form(pred)
    assert g["form"] == "branch around" and g["pairs"] == 2 and len(g["guarded"]) == 1
    uni = [r if r[0] != "@!P0 BRA 0x100" else ["BRA.U !UP0, 0x100", 1, 7, 7, 0] for r in pred]
    assert pb.guard_form(uni)["form"] == "branch around"
    assert pb.guard_form(ARM)["form"] == "none"


def test_aliased_registry():
    reg = {"families": [{"name": "mpa", "rows": [{"id": "none", "kernel": "tl_mpa__none", "row_class": "baseline"}]}]}
    f = pb.Fn("sm_90a", "mpa", "mpa", "tl_mpa__none__fc_rr", "none__fc_rr", "none", "", "fencecut",
              note={"kind": "inherited", "members": ["none:relaxed.repair"], "inherited_from": ["pf_i"]})
    out = pb.aliased_registry(reg, [f])
    row = out["families"][0]["rows"][-1]
    assert row["id"] == "none__fc_rr" and row["kernel"] == "tl_mpa__none__fc_rr" and row["row_class"] == "baseline"
    assert row["fencecut"]["kind"] == "inherited" and row["fencecut"]["copied_from"] == "none"
    assert len(reg["families"][0]["rows"]) == 1          # the input is not modified
    with pytest.raises(RuntimeError):
        pb.aliased_registry(out, [f])


def wrapper_namespace():
    ns = {"__name__": "p6a_job"}
    exec(compile(pb.JOB_PY.replace("__RULE__", json.dumps(pb.GATE_RULE)), "p6a_job.py", "exec"), ns)
    return ns


def launch(row, older, valid=True, warmup=False):
    return {"kind": "launch", "row": row, "arm": row, "valid": valid, "warmup": warmup,
            "counts": {"0": {"match": 100, "older": older}}}


def write_gz(path, recs):
    path.mkdir(parents=True, exist_ok=True)
    with gzip.open(path / "results.jsonl.gz", "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def test_wrapper_gate_verdict(tmp_path):
    ns = wrapper_namespace()
    good = [launch("none", 5, warmup=True)] + [launch("none", 4 if k % 3 else 0) for k in range(6)] + [launch("pT", 0)]
    write_gz(tmp_path / "a", good)
    v = ns["gate_verdict"](tmp_path / "a")
    assert v["ok"] and v["none_weak"] == 4 and v["none_valid"] == 6
    write_gz(tmp_path / "b", good + [launch("pT", 0, valid=False)])
    assert not ns["gate_verdict"](tmp_path / "b")["ok"]
    write_gz(tmp_path / "c", [launch("none", 0) for _ in range(6)])
    assert not ns["gate_verdict"](tmp_path / "c")["ok"]
    write_gz(tmp_path / "d", good + [{"kind": "error", "error": "x"}])
    assert not ns["gate_verdict"](tmp_path / "d")["ok"]


def test_wrapper_manifest_check(tmp_path):
    ns = wrapper_namespace()
    (tmp_path / "f.txt").write_text("x")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"f.txt": pb.sha256(b"x"), "g.txt": "0"}}))
    bad, n = ns["verify"](tmp_path)
    assert n == 2 and bad == ["missing g.txt"]


def test_sizing_respects_budget_and_controls():
    def arm(kind, w, label):
        return pb.Arm(label, label, w, kind)
    arms = [arm("none", 3, "none"), arm("new", 4, "n1"), arm("twin_all", 3, "t1"), arm("inherited", 1, "i1"),
            arm("control", 1, "ctl_no_copy")]
    runs = [pb.Run("h100", "sm_90a", "mpa", "L", {}, list(arms), "t", 3.0),
            pb.Run("h100", "sm_90a", "mpa_t", "L", {}, list(arms), "t", 3.0)]
    pb.size_runs(runs, 120, 0, log=lambda *_: None)
    total = sum(r.planned_s + r.round_s + pb.ENTRY_OVERHEAD_S for r in runs)
    assert total <= 120
    assert all(any(a.kind == "control" for a in r.arms) for r in runs)
    assert all(r.target >= pb.TARGETS[-1] for r in runs)
