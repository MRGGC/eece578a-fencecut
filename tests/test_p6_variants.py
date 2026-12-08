"""scripts/p6_variants.py: pairs, place.jsonl comparison, the stripped probe, and the input gate."""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from fencecut.ptx import parse
from hw.ptxswap import core

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p6_variants", ROOT / "scripts/p6_variants.py")
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)


def kernel(body: str, name: str = "k") -> str:
    return (f".version 9.5\n.target sm_90a\n.address_size 64\n\n"
            f".visible .entry {name}(\n\t.param .u64 {name}_in\n)\n{{\n{body}}}\n")


def test_parse_pair_and_codes():
    assert p6.parse_pair("repair:strict-unweighted") == ("repair", "strict-unweighted", None)
    assert p6.parse_pair("optimize:relaxed@FmhaMainloop") == ("optimize", "relaxed", "FmhaMainloop")
    with pytest.raises(SystemExit):
        p6.parse_pair("repair:bogus")
    assert len(set(p6.CODE.values())) == len(p6.CODE)          # variant names are unambiguous


def test_default_pairs():
    gemm = p6.default_pairs("coop_c1")
    assert "repair:strict-unweighted" in gemm and "optimize:at-use" in gemm and "optimize:unweighted" in gemm
    assert p6.default_pairs("ex52") == p6.REPAIRS
    ex88 = p6.default_pairs("ex88")
    assert ex88[0] == "optimize:relaxed@" + p6.EX88_FWD
    assert all(p.endswith("@" + p6.EX88_BWD) for p in ex88[1:])
    import re
    fwd = "_ZN7cutlass13device_kernelINS_4fmha6kernel28FmhaKernelTmaWarpSpecializedINS1_10collective30FmhaMainloopTma"
    bwd = "_ZN7cutlass13device_kernelINS_4fmha6kernel28FmhaKernelTmaWarpSpecializedINS1_10collective33FmhaBwdMainloopTma"
    assert re.search(p6.EX88_FWD, fwd) and not re.search(p6.EX88_FWD, bwd)
    assert re.search(p6.EX88_BWD, bwd) and not re.search(p6.EX88_BWD, fwd)


def test_compare_row():
    here = {"added": ["Before(guard=None, stmt=3)"], "kept": [], "removed": [], "cost": 40, "fences": 1, "guarded": 0}
    assert p6.compare_row(here, None)["match"] is None
    assert p6.compare_row(here, dict(here))["match"] is True
    r = p6.compare_row(here, dict(here, cost=41))
    assert r["match"] is False and r["mismatch"] == {"cost": {"here": 40, "place_jsonl": 41}}


def test_load_rows(tmp_path, monkeypatch):
    key = "corpus/out/cutlass/x.sm_90a.ptx"
    rows = [{"file": key, "entry": "k", "operation": "repair", "mode": "relaxed", "cost": 1},
            {"file": key, "entry": "k", "operation": "repair", "mode": "relaxed", "cost": 2},   # last wins
            {"file": "corpus/out/cutlass/y.sm_90a.ptx", "entry": "k", "operation": "repair", "mode": "relaxed"},
            {"file": key, "entry": None, "operation": "repair", "mode": "strict", "skipped": "why"}]
    su = [{"file": key, "entry": "k", "operation": "repair", "mode": "strict-unweighted", "cost": 3}]
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "su.jsonl").write_text("".join(json.dumps(r) + "\n" for r in su))
    monkeypatch.setattr(p6, "PLACE", tmp_path / "p.jsonl")
    monkeypatch.setattr(p6, "PLACE_SU", tmp_path / "su.jsonl")
    got = p6.load_rows("x.sm_90a.ptx")
    assert set(got) == {("k", "repair", "relaxed"), ("k", "repair", "strict-unweighted")}
    assert got[("k", "repair", "relaxed")]["cost"] == 2


def test_stripped_comments_out_every_cta_proxy_fence_only():
    body = ("\t.reg .pred %p<2>;\n\tfence.proxy.async.shared::cta;\n\tfence.proxy.async.global;\n"
            "\t@%p1 fence.proxy.async.shared::cta;\n\tfence.mbarrier_init.release.cluster;\n\tret;\n")
    text = kernel(body, "a") + kernel("\tfence.proxy.async.shared::cta;\n\tret;\n", "b")
    out, per = p6.stripped(text)
    assert per == {"a": 2, "b": 1}
    assert out.count("\n") == text.count("\n")                  # line numbers do not move
    left = [s.op for f in parse(out).functions for s in f.stmts if s.kind == "instr"]
    assert "fence.proxy.async.shared::cta" not in left
    assert "fence.proxy.async.global" in left and "fence.mbarrier_init.release.cluster" in left
    assert out.count("stripped for the P6 sensitivity probe") == 3


def test_input_gate_accepts_debug_info_only():
    hdr = '\t.file\t1 "/usr/include/c++/13/bits/stl_algobase.h"\n\t.file\t2 "/usr/local/cuda/include/x.h"\n'
    a = kernel("\t.loc\t1 238 7, function_name $L__s, inlined_at 2 563 9\n\tret;\n") + hdr
    b = a.replace("1 238 7", "1 237 7").replace("c++/13", "c++/16").replace("/usr/local/cuda", "/opt/cuda")
    r = core.ptx_identity(a, b)
    assert not r["only_file_lines"] and r["only_debug_info"] and r["loc_lines_differing"] == 1
    assert core.ptx_accepted(r)
    # a .loc in a CUDA or CUTLASS header (not a host C++ header) is not accepted
    c = a.replace("1 238 7", "2 238 7")
    d = c.replace("2 238 7", "2 237 7")
    assert not core.ptx_identity(c, d)["only_debug_info"]
    # nor a changed inlined_at, nor an instruction
    e = b.replace("inlined_at 2 563", "inlined_at 2 564")
    assert not core.ptx_identity(a, e)["only_debug_info"]
    assert not core.ptx_accepted(core.ptx_identity(a, a.replace("ret;", "exit;")))
