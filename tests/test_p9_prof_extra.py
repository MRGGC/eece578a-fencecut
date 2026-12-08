"""P9 profiling-copy runs (D9): the bundle of hw/p9/prof_extra.py (when built) and their ingestion by
scripts/p9_variants.py (results/p9-profiles, count_source p9-measured, --refresh without a rebuild),
on synthetic entries and on a fake profile made from a real P7 one."""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def pv():
    spec = importlib.util.spec_from_file_location("p9_variants", ROOT / "scripts/p9_variants.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p9_variants"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---- synthetic entry

def site(line, key, warps, static=10, scale="1"):
    return {"line": line, "key": list(key) if key else None, "scale": scale, "warps": sorted(warps),
            "origin": "input", "static": static}


def entry_of(pv, p7):
    """Two variants (one consumer site on block 1; that site plus a producer site on block 2) with
    models built as the builder does: P7 shape "4x4x1" measured, the others null."""
    e = {"kernel": "toy", "harness": "gemm", "gpu": "h100", "shapes": ["4x4x1", "8x4x1", "8x8x1"],
         "model_params": {"producer_warps": [0], "consumer_share": "1"}, "notes": [], "profiles": {},
         "variants": [{"name": "shipped", "sites": [site(1, ("block", 1), {1, 2})]},
                      {"name": "rd", "sites": [site(1, ("block", 1), {1, 2}), site(5, ("block", 2), {0}, 20)]}]}
    sds = pv.gemm_shapes_data(e["shapes"], p7, {}, (2, 2), 132)
    for v in e["variants"]:
        v["models"] = pv.models(pv.sites_of(v), sds, None, None, frozenset({0}), pv.Fraction(1))
    return e


P7 = {"4x4x1": ({("block", 0): 12, ("block", 1): 8, ("block", 2): 4}, 4, "p7/4x4x1.json")}
P9 = {"8x4x1": ({("block", 0): 24, ("block", 1): 24, ("block", 2): 8}, 8, "p9/8x4x1.json")}


def test_shapes_data_prefers_p7_then_p9(pv):
    both = {**P9, "4x4x1": ({("block", 1): 999}, 4, "p9/4x4x1.json")}
    sds = pv.gemm_shapes_data(["4x4x1", "8x4x1", "8x8x1"], P7, both, (2, 2), 132)
    assert [(s.shape, s.source, s.profile) for s in sds] == [
        ("4x4x1", "p7-measured", "p7/4x4x1.json"), ("8x4x1", "p9-measured", "p9/8x4x1.json"), ("8x8x1", None, None)]
    assert sds[2].counts is None and sds[2].units == 16 and sds[2].x == pv.Fraction(16, 16)
    with pytest.raises(SystemExit):     # a P9 profile whose tile count is not the shape's
        pv.gemm_shapes_data(["8x4x1"], {}, {"8x4x1": (P9["8x4x1"][0], 7, "p9/x.json")}, (2, 2), 132)


def test_refresh_models_fills_p9_shape_only(pv):
    e = entry_of(pv, P7)
    before = copy.deepcopy(e)
    assert all(v["models"]["8x4x1"]["count"] is None for v in e["variants"])
    changes = pv.refresh_models(e, P7, P9, (2, 2), 132)
    assert {(c["variant"], c["shape"]) for c in changes} == {("shipped", "8x4x1"), ("rd", "8x4x1")}
    sh, rd = (v["models"]["8x4x1"] for v in e["variants"])
    # 8 tiles: block 1 = 24 / 8 = 3 per tile over 2 warps; block 2 = 8 / 8 = 1 per tile in producer warp 0
    assert sh == {"count": 3.0, "rounds": 1.5, "rounds_producer1": 1.5, "static": 10,
                  "count_source": "p9-measured", "profile": "p9/8x4x1.json"}
    assert rd["count"] == 4.0 and rd["rounds"] == 1.5 and rd["rounds_producer1"] == 2.5 and rd["static"] == 30
    for v, b in zip(e["variants"], before["variants"]):
        assert v["models"]["4x4x1"] == b["models"]["4x4x1"]      # P7 shape untouched
        assert v["models"]["8x8x1"] == b["models"]["8x8x1"]      # no profile: kept as stored
    assert e["profiles"] == {"8x4x1": "p9/8x4x1.json"}
    assert sum("p9-measured" in n for n in e["notes"]) == 1
    # idempotent: a second refresh changes nothing and adds no second note
    assert pv.refresh_models(e, P7, P9, (2, 2), 132) == []
    assert sum("p9-measured" in n for n in e["notes"]) == 1


def test_refresh_models_refuses_stale_sites(pv):
    e = entry_of(pv, P7)
    e["variants"][1]["sites"][1]["key"] = ["block", 0]       # not the sites the build scored
    with pytest.raises(SystemExit):
        pv.refresh_models(e, P7, P9, (2, 2), 132)


def test_refresh_replaces_closed_form(pv):
    e = entry_of(pv, P7)
    e["variants"][0]["models"]["8x4x1"] = {"count": 2.5, "rounds": 1.25, "rounds_producer1": 1.25, "static": 10,
                                           "count_source": "p7-closed-form"}
    ch = pv.refresh_models(e, P7, P9, (2, 2), 132)
    c = next(c for c in ch if c["variant"] == "shipped")
    assert c["old"]["count_source"] == "p7-closed-form" and c["new"] == {"count": 3.0, "rounds": 1.5,
                                                                          "count_source": "p9-measured"}


# ---- a fake P9 profile made from a real P7 one (pingpong_c1)

STEM = "gemm_sm90_pingpong_c1.sm_90a"
P7_DIR = ROOT / "results/p7-profiles/cutlass" / STEM
MANIFEST = ROOT / "results/p9-variants.json"


def pingpong_entry():
    data = json.loads(MANIFEST.read_text())
    return next(k for k in data["kernels"] if k["kernel"] == "pingpong_c1")


def fake_p9(tmp_path, shape="8192x4096x64", tiles=2048, factor=2, check_ok=True, map_bytes=None):
    """P9_PROFILES/cutlass/<stem>/: P7's MAP and the 4096x4096x64 profile renamed to `shape`, every
    counter x factor (tiles x factor): the per-tile counts, hence the models, equal 4096x4096x64's."""
    d = tmp_path / "cutlass" / STEM
    d.mkdir(parents=True)
    (d / "MAP.json").write_bytes(map_bytes if map_bytes is not None else (P7_DIR / "MAP.json").read_bytes())
    rec = json.loads((P7_DIR / "h100.4096x4096x64.json").read_text())
    rec["shape"]["name"] = shape
    rec["tiles"], rec["counts"] = tiles, [c * factor for c in rec["counts"]]
    rec["check"]["ok"] = check_ok
    rec["harness"]["part"] = "gemm_p9prof_pp_h100"
    (d / f"h100.{shape}.json").write_text(json.dumps(rec))
    return d


needs_real = pytest.mark.skipif(not (P7_DIR / "MAP.json").exists() or not MANIFEST.exists(),
                                reason="P7 pingpong_c1 profiles or the P9 manifest missing")


@needs_real
def test_refresh_entry_with_fake_profile(pv, tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "P9_PROFILES", tmp_path)
    d = fake_p9(tmp_path)
    e = pingpong_entry()
    for v in e["variants"]:          # as before any P9 profile: the shape unscored
        v["models"]["8192x4096x64"] = {"count": None, "rounds": None, "rounds_producer1": None,
                                       "static": v["models"]["8192x4096x64"]["static"], "count_source": None}
    stored = {v["name"]: copy.deepcopy(v["models"]["8192x8192x64"]) for v in e["variants"]}
    changes = pv.refresh_entry(e)
    assert changes
    for v in e["variants"]:
        new, ref = v["models"]["8192x4096x64"], v["models"]["4096x4096x64"]
        for k in ("count", "rounds", "rounds_producer1", "static"):
            assert new[k] == ref[k], (v["name"], k)
        assert new["count_source"] == "p9-measured" and new["profile"] == str((d / "h100.8192x4096x64.json").resolve())
        assert v["models"]["8192x8192x64"] == stored[v["name"]]    # no profile in this fake dir: kept
    assert e["profiles"]["8192x4096x64"] == str((d / "h100.8192x4096x64.json").resolve())


@needs_real
def test_load_p9_profiles_gates(pv, tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "P9_PROFILES", tmp_path)
    e = pingpong_entry()
    _, cmap = pv.load_profiles(STEM, "cutlass", "h100", e["entry"])
    assert pv.load_p9_profiles(STEM, "cutlass", "h100", e["entry"], cmap) == {}      # no dir: nothing
    fake_p9(tmp_path, map_bytes=(P7_DIR / "MAP.json").read_bytes() + b"\n")
    with pytest.raises(SystemExit):        # a MAP that is not P7's, byte for byte
        pv.load_p9_profiles(STEM, "cutlass", "h100", e["entry"], cmap)


@needs_real
def test_load_p9_profiles_refuses_failed_check(pv, tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "P9_PROFILES", tmp_path)
    fake_p9(tmp_path, check_ok=False)
    e = pingpong_entry()
    _, cmap = pv.load_profiles(STEM, "cutlass", "h100", e["entry"])
    with pytest.raises(SystemExit):
        pv.load_p9_profiles(STEM, "cutlass", "h100", e["entry"], cmap)


# ---- the bundle (when built)

BUNDLE = ROOT / "build/jobs/p9/p9-prof-h100"


def test_profile_path_layout():
    sys.path.insert(0, str(ROOT / "hw/p7"))
    import profjson
    saved = profjson.ROOT
    try:
        profjson.ROOT = "p9-prof"
        assert profjson.rel_path("cutlass", STEM, "h100", "8192x4096x64") == \
            f"p9-prof/cutlass/{STEM}/h100.8192x4096x64.json"
    finally:
        profjson.ROOT = saved


@pytest.mark.skipif(not BUNDLE.is_dir(), reason="build/jobs/p9/p9-prof-h100 not built")
def test_bundle_plan():
    from hw.p9 import prof_extra as px
    man = json.loads((ROOT / "build/jobs/p9/p9-prof-h100.manifest.json").read_text())
    assert man["job_timeout_s"] <= px.MAX_JOB_TIMEOUT_S
    r1 = json.loads(px.R1_PLAN.read_text())["binaries"]
    seen = {}
    for cfg, name in px.PART_NAMES.items():
        plan = json.loads((BUNDLE / name / "plan.json").read_text())
        assert plan["profile_root"] == "p9-prof"
        assert plan["profile_shapes"] == [[int(x) for x in s.split("x")] + [2] for s in px.POINTS[cfg]]
        assert [(p["config"], p["variant"], p["compare_with"]) for p in plan["profiles"]] == [(cfg, "prof", "original")]
        stem = plan["profiles"][0]["name_arch"]
        assert stem == f"gemm_sm90_{cfg}.sm_90a"
        assert plan["profiles"][0]["map_sha256"] == px_sha(ROOT / "results/p7-profiles/cutlass" / stem / "MAP.json")
        assert all(r1[a] == h for a, h in plan["binaries"].items())
        seen[cfg] = [s for s in px.POINTS[cfg]]
    assert seen == {"coop_c1": ["8192x8192x64"], "pingpong_c1": ["8192x4096x64", "8192x8192x64"]}


def px_sha(p):
    import hashlib
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def test_unprofiled_note_dropped_once_every_shape_is_profiled(pv):
    e = entry_of(pv, P7)
    e["notes"] = ["unprofiled shapes: count null (D9)", "other"]
    pv.refresh_models(e, P7, P9, (2, 2), 132)              # 8x8x1 still unprofiled: the note stays
    assert "unprofiled shapes: count null (D9)" in e["notes"]
    p9 = {**P9, "8x8x1": ({("block", 1): 48, ("block", 2): 16}, 16, "p9/8x8x1.json")}
    pv.refresh_models(e, P7, p9, (2, 2), 132)
    assert not any(n.startswith("unprofiled shapes:") for n in e["notes"]) and "other" in e["notes"]
    assert sum("p9-measured" in n for n in e["notes"]) == 1


def test_write_refreshed_keeps_concurrent_fields(pv, tmp_path, monkeypatch):
    e = entry_of(pv, P7)
    for v in e["variants"]:
        v["clean_sass"] = {"class": "old"}
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"schema": "p9-variants/1", "kernels": [e]}))
    monkeypatch.setattr(pv, "MANIFEST", man)
    r = copy.deepcopy(e)
    pv.refresh_models(r, P7, P9, (2, 2), 132)
    data = json.loads(man.read_text())                     # someone else rewrites clean_sass meanwhile
    data["kernels"][0]["variants"][1]["clean_sass"] = {"class": "new"}
    man.write_text(json.dumps(data))
    pv.write_refreshed([r])
    got = json.loads(man.read_text())["kernels"][0]
    assert got["variants"][1]["clean_sass"] == {"class": "new"}
    assert got["variants"][1]["models"]["8x4x1"]["count_source"] == "p9-measured"
    assert got["profiles"] == {"8x4x1": "p9/8x4x1.json"}
