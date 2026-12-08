"""P6 follow-up: scripts/p6_followup.py (the acqrel substitution, comparison modulo comments, the
predicted SASS counts and the SASS order gate), the build-set tag (hw/ptxswap/kernels.py), the new
options of hw/ptxswap/part.py and hw/assemble_bundle.py, and the worker's wrong-element fields."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

from fencecut.ptx import parse
from hw import assemble_bundle as ab
from hw.ptxswap import core
from hw.ptxswap import kernels as kmod
from hw.ptxswap import part as partmod

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = sys.modules.get(name)
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod        # dataclasses look their module up there
        spec.loader.exec_module(mod)
    return mod


pf = load("p6_followup")
pb = load("p6a_build")


def kernel(body: str, name: str = "k") -> str:
    return (f".version 9.5\n.target sm_90a\n.address_size 64\n\n"
            f".visible .entry {name}(\n\t.param .u64 {name}_in\n)\n{{\n{body}}}\n")


# ---------------------------------------------------------------------------------- PTX edits

def test_acqrel_replaces_every_cta_proxy_fence_only():
    body = ("\t.reg .pred %p<2>;\n\tfence.proxy.async.shared::cta;\n\tfence.proxy.async.global;\n"
            "\t@!%p1 fence.proxy.async.shared::cta;\n\tfence.mbarrier_init.release.cluster;\n\tret;\n")
    text = kernel(body, "a") + kernel("\t{\n\tfence.proxy.async.shared::cta;\n\t}\n\tret;\n", "b")
    out, per = pf.acqrel(text)
    assert per == {"a": 2, "b": 1}
    assert out.count("\n") == text.count("\n")                   # line numbers do not move
    stmts = [(s.op, s.pred, s.pred_neg) for f in parse(out).functions for s in f.stmts if s.kind == "instr"]
    ops = [s[0] for s in stmts]
    assert "fence.proxy.async.shared::cta" not in ops
    assert ops.count("fence.acq_rel.cta") == 3
    assert ("fence.acq_rel.cta", "%p1", True) in stmts             # the guard is kept
    assert "fence.proxy.async.global" in ops and "fence.mbarrier_init.release.cluster" in ops
    assert pf.fence_count(text) == {"a": 2, "b": 1} and pf.fence_count(out) == {}
    # idempotent on a module without proxy fences
    assert pf.acqrel(out) == (out, {})


def test_normalize_modulo_comments():
    a = kernel("\tfence.proxy.async.shared::cta;\n\tbar.sync 0;\n\tret;\n")
    b = kernel("\t/* removed by fencecut: fence.proxy.async.shared::cta; */\n\t// a note\n"
               "\tfence.proxy.async.shared::cta; // placed\n\tbar.sync 0;   \n\n\tret;\n")
    assert pf.same_modulo_comments(a, b)
    c = kernel("\tbar.sync 0;\n\tfence.proxy.async.shared::cta;\n\tret;\n")   # a moved fence differs
    assert not pf.same_modulo_comments(a, c)
    stripped = kernel("\t/* stripped for the P6 sensitivity probe: fence.proxy.async.shared::cta; */\n"
                      "\tbar.sync 0;\n\tret;\n")
    assert pf.normalize(stripped) == pf.normalize(kernel("\tbar.sync 0;\n\tret;\n"))


def test_predicted_counts():
    text = kernel("\tfence.proxy.async.shared::cta;\n\tfence.proxy.async.shared::cta;\n\tret;\n", "g")
    # what stripped leaves (3, from fence.mbarrier_init) plus one per live PTX fence
    assert pf.predicted_counts({"g": 3, "ref": 0}, text) == {"g": 5, "ref": 0}
    assert pf.predicted_counts({"g": 3}, pf.acqrel(text)[0]) == {"g": 3}
    assert pf.expected_sass(["g"], {"g": 7}, {"g": 5}) == {"g": {"fence_view_async": [7, 5], "fence_addrs": []}}
    assert pf.expected_sass(["g"], {"g": 7}, None)["g"]["fence_view_async"] is None


# ---------------------------------------------------------------------------------- SASS order gate

def rows(*texts):
    """SASS rows [text, stall, wr, rd, wait]; a NOP drain waits on every scoreboard (wait mask 0x3f)."""
    return [[t, 1, 7, 7, 0x3F if t == "NOP" else 0] for t in texts]


def labels(*texts):
    return pf.labels_of(pb.to_insns(rows(*texts)))


PARENT = ("STS [R1], R2", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "BAR.SYNC.DEFER_BLOCKING 0x0",
          "LDS R3, [R4]", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "STS [R5], R6", "UTMASTG [UR4], [UR6]", "EXIT")


def test_labels_of_collapses_pairs_and_placebos():
    lab = labels(*PARENT)
    assert lab.count("MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S") == 2
    lab = labels("STS [R1], R2", "MEMBAR.ALL.CTA", "NOP", "BAR.SYNC.DEFER_BLOCKING 0x0")
    assert "PLACEBO" in lab and "MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S" not in lab


def test_removal_gate():
    parent = labels(*PARENT)
    child = labels("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "LDS R3, [R4]", "STS [R5], R6",
                   "UTMASTG [UR4], [UR6]", "EXIT")
    g = pf.removal_gate(parent, child, 2)
    assert g["ok"] and g["removed_positions"] == [0, 1] and g["parent_pairs"] == 2 and g["child_pairs"] == 0
    assert not pf.removal_gate(parent, child, 1)["ok"]           # the expected count must match
    # soft ops may move inside the gap a removed pair merged (LDS and STS around the second pair)
    merged = labels("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "STS [R5], R6", "LDS R3, [R4]",
                    "UTMASTG [UR4], [UR6]", "EXIT")
    assert pf.removal_gate(parent, merged, 2)["ok"]
    # ... but not across a hard op that stays (STS moved past the TMA store)
    moved = labels("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x0", "LDS R3, [R4]", "UTMASTG [UR4], [UR6]",
                   "STS [R5], R6", "EXIT")
    g = pf.removal_gate(parent, moved, 2)
    assert not g["ok"] and g["order_equal_without_pairs"] is True
    # one pair kept: some choice of the removed pair must reproduce the child
    one = labels("STS [R1], R2", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "BAR.SYNC.DEFER_BLOCKING 0x0",
                 "LDS R3, [R4]", "STS [R5], R6", "UTMASTG [UR4], [UR6]", "EXIT")
    g = pf.removal_gate(parent, one, 1)
    assert g["ok"] and g["removed_positions"] == [1]
    # a hard op changed is not a removal
    other = labels("STS [R1], R2", "BAR.SYNC.DEFER_BLOCKING 0x1", "LDS R3, [R4]", "STS [R5], R6",
                   "UTMASTG [UR4], [UR6]", "EXIT")
    assert not pf.removal_gate(parent, other, 2)["ok"]


def test_neutral_gate():
    parent = labels(*PARENT)
    drain_texts = [("NOP" if t == "FENCE.VIEW.ASYNC.S" else t) for t in PARENT]
    drain = labels(*drain_texts)
    g = pf.neutral_gate(parent, drain, 2)
    assert g["ok"] and g["neutralized"] == [0, 1] and g["neutral_forms"] == {"PLACEBO": 2}
    assert pb.twin_gate(rows(*PARENT), rows(*drain_texts), 2)["ok"]      # agrees with the litmus twin gate
    assert not pf.neutral_gate(parent, drain, 1)["ok"]
    # MEMBAR.ALL.CTA alone (no drain NOP) also neutralizes the pair
    bare = labels(*[t for t in PARENT if t != "FENCE.VIEW.ASYNC.S"])
    g = pf.neutral_gate(parent, bare, 2)
    assert g["ok"] and g["neutral_forms"] == {"MEMBAR.ALL.CTA": 2}
    # one pair kept, one neutralized
    half = list(PARENT)
    half[6] = "NOP"
    g = pf.neutral_gate(parent, labels(*half), 1)
    assert g["ok"] and g["neutralized"] == [1]
    # removing a pair, or moving a soft op across a hard one, is not a neutralization
    assert not pf.neutral_gate(parent, labels(*[t for t in PARENT if "MEMBAR" not in t and "FENCE" not in t]), 2)["ok"]
    swapped = list(drain_texts)
    swapped[7], swapped[8] = drain_texts[8], drain_texts[7]
    g = pf.neutral_gate(parent, labels(*swapped), 2)
    assert not g["ok"]


# ---------------------------------------------------------------------------------- build-set tag

def test_kernel_tag_dirs():
    k = kmod.Kernel("coop_c1")
    assert k.build == kmod.F / "build/hw/coop_c1" and k.p6 == kmod.F / "build/p6/coop_c1" and k.tag is None
    t = kmod.Kernel("coop_c1", "followup")
    assert t.build == kmod.F / "build/hw_followup/coop_c1" and t.p6 == kmod.F / "build/p6_followup/coop_c1"
    assert t.kept_ptx().parent == t.build / "original/keep" and t.corpus_ptx == k.corpus_ptx
    with pytest.raises(ValueError):
        kmod.tag_dirs("../x")


# ---------------------------------------------------------------------------------- part.py options

def test_parse_shape():
    assert partmod.parse_shape("1024x2048x1024") == [1024, 2048, 1024, 5]
    assert partmod.parse_shape("2000X3992x1048x3") == [2000, 3992, 1048, 3]
    with pytest.raises(Exception):
        partmod.parse_shape("1024x2048")


class FakeKernel:
    """Just what part.main reads of a Kernel, in a temp tree."""
    root: pathlib.Path

    def __init__(self, name, tag=None):
        self.name, self.tag, self.kind = name, tag, "gemm"
        self.arch, self.corpus_file, self.source = "sm_90a", f"{name}.ptx", "/s/cutlass_gemm.cu"
        self.build = self.root / ("hw_" + tag if tag else "hw") / name
        self.p6 = self.root / ("p6_" + tag if tag else "p6") / name

    def dir(self, v):
        return self.build / v

    def binary(self, v):
        return self.build / v / self.name


def _fake_tree(root: pathlib.Path, tag: str, gate_ok: bool = True) -> None:
    FakeKernel.root = root
    for name in ("coop_c1",):
        k = FakeKernel(name, tag)
        variants = {}
        for v in ("base", "stripped", "acqrel", "srs"):
            k.dir(v).mkdir(parents=True)
            k.binary(v).write_bytes(f"{name} {v}".encode())
            variants[v] = {"binary_sha256": core.sha256(k.binary(v)), "cubin_sha256": "c", "fence_count": {}}
        k.dir("original").mkdir(parents=True)
        (k.dir("original") / "cmd.txt").write_text("nvcc ...\n")
        (k.build / "verify.json").write_text(json.dumps({
            "ok": True, "gates": {"aa": True}, "variants": variants,
            "checks": {"aa": {"binary_equal": True},
                       "ptx_identity": {"identical": False, "changed_lines": 6, "only_file_lines": True}}}))
        (k.build / "order_gate.json").write_text(json.dumps({"ok": gate_ok, "arms": {
            "stripped": {"ok": gate_ok}, "acqrel": {"ok": True}, "or_acqrel": {"shipped": False}}}))
        k.p6.mkdir(parents=True)
        (k.p6 / "variants.json").write_text(json.dumps({"variants": [
            {"name": "stripped", "parent": "base", "operation_kind": "stripped"},
            {"name": "acqrel", "parent": "base", "operation_kind": "acqrel"},
            {"name": "srs", "parent": "stripped", "operation_kind": "repair"}]}))


def test_part_tagged_options(tmp_path, monkeypatch):
    _fake_tree(tmp_path, "followup")
    monkeypatch.setattr(partmod, "Kernel", FakeKernel)
    monkeypatch.setattr(partmod, "PARTS", tmp_path / "parts")
    monkeypatch.setattr(partmod, "F", tmp_path)
    args = ["h100", "--tag", "followup", "--gemms", "coop_c1", "--examples", "--shapes", "1024x2048x1024",
            "2000x3992x1048x3", "--seeds", "1", "2", "--probes", "stripped", "acqrel",
            "--timeout-s", "270", "--budget-s", "245"]
    assert partmod.main(args) == 0
    d = tmp_path / "parts/cutlass_h100_followup"           # default name of a tagged part
    plan = json.loads((d / "plan.json").read_text())
    assert plan["gemm_shapes"] == [[1024, 2048, 1024, 5], [2000, 3992, 1048, 3]] and plan["seeds"] == [1, 2]
    assert plan["budget_s"] == 245 and plan["examples"] == [] and plan["tag"] == "followup"
    assert plan["gemms"] == [{"config": "coop_c1", "variants": ["stripped", "acqrel", "srs"],
                              "probes": ["stripped", "acqrel"]}]
    assert json.loads((d / "part.json").read_text())["timeout_s"] == 270
    prov = json.loads((d / "provenance.json").read_text())["coop_c1"]
    assert prov["order_gate"] == {"stripped": True, "acqrel": True, "or_acqrel": "not shipped"}
    assert prov["variant_meta"]["srs"]["parent"] == "stripped"
    # --variants restricts what ships
    assert partmod.main(args + ["--name", "x_h100", "--variants", "stripped", "srs"]) == 0
    plan = json.loads((tmp_path / "parts/x_h100/plan.json").read_text())
    assert plan["gemms"][0]["variants"] == ["stripped", "srs"] and plan["gemms"][0]["probes"] == ["stripped"]


def test_part_refusals(tmp_path, monkeypatch):
    _fake_tree(tmp_path, "followup", gate_ok=False)
    monkeypatch.setattr(partmod, "Kernel", FakeKernel)
    monkeypatch.setattr(partmod, "PARTS", tmp_path / "parts")
    base = ["h100", "--tag", "followup", "--gemms", "coop_c1", "--examples"]
    with pytest.raises(SystemExit, match="order gate failed"):
        partmod.main(base)
    with pytest.raises(SystemExit, match="frozen P6 part"):
        partmod.main(base + ["--name", "cutlass_h100"])
    with pytest.raises(SystemExit, match="budget"):
        partmod.main(base + ["--timeout-s", "200", "--budget-s", "200"])
    (FakeKernel("coop_c1", "followup").build / "order_gate.json").unlink()
    with pytest.raises(SystemExit, match="no order_gate.json"):
        partmod.main(base)
    assert not (tmp_path / "parts").exists()                   # nothing written


# ---------------------------------------------------------------------------------- assemble_bundle options

def _part(parts: pathlib.Path, name: str, gpu: str = "h100", timeout: int = 100) -> None:
    d = parts / name
    d.mkdir(parents=True)
    (d / "run.py").write_text("print('hi')\n")
    (d / "part.json").write_text(json.dumps({"name": name, "gpu": gpu, "timeout_s": timeout,
                                             "files": {"run.py": core.sha256(d / "run.py")}}))


def test_assemble_bundle_parts_and_name(tmp_path, monkeypatch, capsys):
    parts = tmp_path / "build/jobs/p6_parts"
    for n in ("cutlass_h100", "tilelang_h100", "cutlass_h100_followup"):
        _part(parts, n)
    (tmp_path / "runpod").mkdir()
    (tmp_path / "runpod/endpoints.json").write_text(json.dumps({"h100": {"usd_per_s": 0.001}}))
    (tmp_path / "hw/ptxswap").mkdir(parents=True)
    shutil.copy2(ROOT / "hw/ptxswap/run_all.py", tmp_path / "hw/ptxswap/run_all.py")
    monkeypatch.setattr(ab, "F", tmp_path)
    monkeypatch.setattr(ab, "PARTS", parts)
    # explicit part list and bundle name
    assert ab.main(["--gpu", "h100", "--parts", "cutlass_h100_followup", "--name", "p6_h100_followup",
                    "--note", "P6 follow-up"]) == 0
    out = capsys.readouterr().out
    dest = tmp_path / "build/jobs/p6_h100_followup"
    meta = json.loads((dest / "parts.json").read_text())
    assert meta["bundle"] == "p6_h100_followup" and meta["parts"] == ["cutlass_h100_followup"]
    man = json.loads((tmp_path / "build/jobs/p6_h100_followup.manifest.json").read_text())
    assert man["job_timeout_s"] == 130 and man["worst_case_usd"] == round((130 + 60 + 5) * 0.001, 3)
    assert "--bundle build/jobs/p6_h100_followup --timeout 130" in out and "--note 'P6 follow-up'" in out
    assert not (tmp_path / "build/jobs/p6_h100").exists()
    # the default is unchanged: every *_h100 part (the follow-up part's name does not end in _h100)
    assert ab.main(["--gpu", "h100"]) == 0
    meta = json.loads((tmp_path / "build/jobs/p6_h100/parts.json").read_text())
    assert meta["bundle"] == "p6_h100" and meta["parts"] == ["cutlass_h100", "tilelang_h100"]
    assert "--note 'P6 production kernels (cutlass_h100, tilelang_h100)'" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="frozen P6 bundle"):
        ab.main(["--gpu", "h100", "--parts", "cutlass_h100_followup", "--name", "p6_h100_ex88"])
    with pytest.raises(SystemExit, match="no part dir"):
        ab.main(["--gpu", "h100", "--parts", "nope", "--name", "p6_x"])


# ---------------------------------------------------------------------------------- worker: where D is wrong

FAKE_GEMM = r'''#!/usr/bin/env python3
import json, sys
m, n, k, iters, seed, check = map(int, sys.argv[1:7])
variant = "VARIANT"
h = "%016x" % (m * 1000003 + n * 7919 + k * 31 + seed)
bad = 3 if variant == "stripped" else 0
tiles = ((m + 127) // 128) * ((n + 127) // 128)
print(json.dumps({"ok": bad == 0, "mismatches": bad, "d_hash": h if not bad else "f" * 16, "ref_hash": h,
                  "checked_iterations": iters, "iter_mismatches_total": 0, "iter_hash_differs": 0,
                  "iter_mismatches": [0] * iters, "ms_per_gemm": 0.1, "tile_m": 128, "tile_n": 128,
                  "tiles": tiles, "wrong_tiles": 2 if bad else 0, "check_wrong_tiles": [2 if bad else 0] + [0] * iters,
                  "wrong_samples": [{"check": 0, "row": 1, "col": 2, "got": None, "want": 3, "got_raw": 65535,
                                     "want_raw": 16896}] if bad else []}))
sys.exit(0 if bad == 0 else 2)
'''


def test_worker_keeps_wrong_element_fields(tmp_path: pathlib.Path):
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for v in ("original", "acqrel", "stripped", "srs"):
        p = src / f"g__{v}"
        p.write_text(FAKE_GEMM.replace("VARIANT", v))
        files[f"bin/g__{v}"] = p
    d = tmp_path / "part"
    d.mkdir()
    (d / "bins.tar.xz").write_bytes(partmod.xz_tar(files))
    plan = {"name": "fake", "budget_s": 60, "archive": "bins.tar.xz", "gemm_shapes": [[1024, 2048, 64, 2]],
            "seeds": [1, 2], "gemms": [{"config": "g", "variants": ["stripped", "acqrel", "srs"],
                                        "probes": ["stripped", "acqrel"]}],
            "examples": [], "binaries": {arc: core.sha256(p) for arc, p in files.items()}}
    (d / "plan.json").write_text(json.dumps(plan))
    shutil.copy2(ROOT / "hw/ptxswap/worker.py", d / "run.py")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "fake.json").read_text())
    assert res["ok"] is True                                    # srs passes; the probes are findings
    assert [c["variant"] for c in res["cases"]] == ["srs", "srs"]
    probes = {(p["variant"], p["seed"]): p for p in res["probe"]}
    assert set(probes) == {("stripped", 1), ("stripped", 2), ("acqrel", 1), ("acqrel", 2)}
    s = probes[("stripped", 1)]
    assert not s["pass"] and s["tiles"] == 128 and s["wrong_tiles"] == 2 and s["check_wrong_tiles"] == [2, 0, 0]
    assert s["wrong_samples"][0]["got"] is None and s["wrong_samples"][0]["got_raw"] == 65535
    a = probes[("acqrel", 1)]
    assert a["pass"] and a["wrong_tiles"] == 0 and a["wrong_samples"] == []
