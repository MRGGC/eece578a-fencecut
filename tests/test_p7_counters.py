"""eval/p7_counters.py (P7 counter checks: rule 3 for the GEMMs, the first-sink path, varying slots
and their gate, closed-form fits of dynamic cost) on small fabricated profiles."""
import json
import pathlib
import sys
from fractions import Fraction

import pytest

from fencecut.ptx import parse
from fencecut.sites import Before, Split, site_of
from p7fab import fig2_counts, make_profile
from test_repair import graphs_of

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus/out"
FIG2 = CORPUS / "synthetic/fig2_none.sm_90a.ptx"
COOP = CORPUS / "cutlass/gemm_sm90_coop_c1.sm_90a.ptx"
needs_fig2 = pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")
needs_coop = pytest.mark.skipif(not COOP.exists(), reason="run corpus/build.py cutlass first")

sys.path.insert(0, str(ROOT / "eval"))
import dynamic as dyn  # noqa: E402
import p7_counters as pc  # noqa: E402


# ---------------------------------------------------------------------------------- exact algebra

def test_lstsq_exact_and_rank():
    X = [[128, 128], [512, 132], [256, 132], [1024, 132]]
    y = [12 * 128 - 8 * 128, 12 * 512 - 8 * 132, 12 * 256 - 8 * 132, 12 * 1024 - 8 * 132]
    coef, rank, res = pc.lstsq(X, y)
    assert coef == [12, -8] and rank == 2 and all(r == 0 for r in res)
    # a dependent column gets 0; an inconsistent y leaves residuals
    coef, rank, res = pc.lstsq([[1, 2], [2, 4], [3, 6]], [1, 2, 4])
    assert rank == 1 and coef[1] == 0 and any(r != 0 for r in res)
    coef, _, res = pc.lstsq([[2], [4]], [1, 2])
    assert coef == [Fraction(1, 2)] and res == [0, 0]


def _gemm_shapes(S=6, cluster=1):
    out = []
    for name, T, C, m, n, k in (("1024x2048x1024", 128, 128, 1024, 2048, 1024),
                                ("2000x3992x1048", 512, 132, 2000, 3992, 1048),
                                ("2048x2048x2048", 256, 132, 2048, 2048, 2048),
                                ("4096x4096x64", 1024, 132, 4096, 4096, 64)):
        kt = -(-k // 64)
        out.append({"shape": name, "T": T, "C": C, "kt": kt, "S": S, "R": int(n > m), "G": int(kt < S),
                    "full": m % 256 == 0 and n % 256 == 0 and k % 64 == 0, "cluster": cluster})
    return out


def test_smallest_fit_picks_the_structural_term():
    sh = _gemm_shapes()
    f = pc.smallest_fit("outside", sh, [12 * v["C"] for v in sh])
    assert f["terms"] == ["C"] and f["coef"] == ["12"] and f["dof"] == 3
    f = pc.smallest_fit("outside", sh, [2 * v["T"] - 2 * v["C"] for v in sh])
    assert f["terms"] == ["T", "C"] and f["coef"] == ["2", "-2"] and f["dof"] == 2
    # the consumer mainloop: 8 warps x (kt - 1) per tile; its back edge (kt - 2)+
    f = pc.smallest_fit("kloop", sh, [8 * v["T"] * (v["kt"] - 1) for v in sh])
    assert f["terms"] == ["T*(kt-1)+"] and f["coef"] == ["8"]
    f = pc.smallest_fit("kloop", sh, [8 * v["T"] * max(v["kt"] - 2, 0) for v in sh])
    assert f["terms"] == ["T*(kt-2)+"]
    # a branch on kt < S: only the K = 64 shape, so the G term fits that shape by itself
    f = pc.smallest_fit("outside", sh, [8 * v["T"] * v["G"] for v in sh])
    assert f["terms"] == ["T*G"] and f["lone_terms"] == ["T*G"]
    # the raster-order branch
    f = pc.smallest_fit("outside", sh, [12 * v["C"] * v["R"] for v in sh])
    assert f["terms"] == ["C*R"]
    assert pc.smallest_fit("outside", sh, [0, 0, 0, 0])["size"] == 0
    assert pc.smallest_fit("outside", sh, [1, 7, 3, 11]) is None
    # 2-CTA clusters: one CTA of the pair issues, half-integer coefficients allowed
    sh2 = _gemm_shapes(cluster=2)
    assert pc.smallest_fit("outside", sh2, [v["T"] // 2 for v in sh2])["coef"] == ["1/2"]
    assert pc.smallest_fit("outside", sh, [v["T"] // 2 for v in sh]) is None


def test_requested_model():
    sh = _gemm_shapes()
    f = pc.fit_terms(lambda v: pc.requested_terms("kloop", v), sh, [8 * v["T"] * (v["kt"] - 1) for v in sh])
    assert f["exact"] and f["coef"] == ["8", "-8", "0"] and f["dof"] == 1
    # (kt - 2)+ is not linear in kt at kt = 1
    f = pc.fit_terms(lambda v: pc.requested_terms("kloop", v), sh, [8 * v["T"] * max(v["kt"] - 2, 0) for v in sh])
    assert not f["exact"]


# ---------------------------------------------------------------------------------- rule 3 on coop_c1

def _coop_kernel(tmp_path, rule_for):
    text = COOP.read_text()
    graphs = graphs_of(parse(text))
    d = tmp_path / "cutlass" / "gemm_sm90_coop_c1.sm_90a"
    for v in _gemm_shapes():
        m, n, k = (int(x) for x in v["shape"].split("x"))
        make_profile(d, graphs, rule_for(graphs, v), shape=v["shape"], tiles=v["T"], text=text,
                     args={"m": m, "n": n, "k": k, "cluster_m": 1})
    return pc.load_kernel(d, CORPUS)


@needs_coop
def test_rule3_as_written_fails_on_per_cta_terms(tmp_path):
    def rule_for(graphs, v):
        main = next(fg for fg in graphs if "device_kernel" in fg.func.name)

        def rule(entry, key):
            if entry != main.func.name:
                return 0
            if key == ("block", 0):
                return 12 * v["C"]                       # 12 warps x C CTAs
            if pc.in_kloop(main.cfg, key):
                return v["T"] * v["kt"]
            return v["T"]
        return rule
    kern = _coop_kernel(tmp_path, rule_for)
    r = pc.rule3_gemm(kern)
    assert [s["C"] for s in r["shapes"]] == [128, 132, 132, 132]
    assert r["stages"] == 6 and {L["id"] for L in r["kloops"]} == {9, 11}
    aw = r["as_written"]
    assert not aw["ok"] and aw["fail"] == 1 and aw["causes"] == {"per-CTA term": 1}
    k0 = next(k for k in r["keys"] if k["key"] == ["block", 0])
    assert k0["fit"]["terms"] == ["C"] and k0["fit"]["coef"] == ["12"]
    kl = next(k for k in r["keys"] if k["key"] == ["block", 84])
    assert kl["region"] == "kloop" and kl["as_written_ok"] and kl["fit"]["terms"] == ["T*kt"]
    assert r["structural"]["fit"] == r["structural"]["nonvarying"]


@needs_coop
def test_classify_and_balance_on_coop_c1():
    graphs = graphs_of(parse(COOP.read_text()))
    cfg = next(fg for fg in graphs if "device_kernel" in fg.func.name).cfg
    assert pc.classify_key(cfg, ("edge", 54, 1))["class"] == "tile-loop exit edge"
    assert pc.classify_key(cfg, ("edge", 54, 0))["class"] == "tile-loop back edge"
    assert pc.classify_key(cfg, ("edge", 88, 0))["class"] == "K-loop back edge"
    for key in (("edge", 84, 0), ("block", 85), ("edge", 86, 0)):
        assert pc.classify_key(cfg, key)["class"] == "mbarrier try_wait/retry", key
    assert pc.retry_block(cfg, 85) and not pc.retry_block(cfg, 56)      # 56: a plain blocking wait
    # the review's counts at 4096x4096x64: block 54 = 2T, back edge 2(T - C), exit 221
    counts = {("block", 54): 2048, ("edge", 54, 0): 1784, ("edge", 54, 1): 221}
    assert pc.out_flow(cfg, counts, 54) == 2005
    assert pc.out_flow(cfg, {("block", 54): 2048, ("edge", 54, 0): 1784}, 54) is None


# ---------------------------------------------------------------------------------- Figure 2: path, gate, fits

def _fig2_kernel(tmp_path, ks=(0, 4, 64), N=64, ctas=64, varying=None, zero=None):
    text = FIG2.read_text()
    graphs = graphs_of(parse(text))
    d = tmp_path / "synthetic" / "fig2_none.sm_90a"
    for k in ks:
        n, k = k if isinstance(k, tuple) else (N, k)
        rule = fig2_counts(n, k, ctas)
        if zero is not None:
            rule = (lambda r: lambda e, key: 0 if key == zero else r(e, key))(rule)
        make_profile(d, graphs, rule, shape=f"k{k}" if n == N else f"n{n}k{k}", tiles=ctas * n, text=text,
                     args={"ctas": ctas, "iterations": n, "rare": k},
                     varying=(varying or {}).get(k, ()))
    return pc.load_kernel(d, CORPUS), graphs


@needs_fig2
def test_first_sink_path(tmp_path):
    kern, _ = _fig2_kernel(tmp_path)
    per = pc.first_sink_path(kern)["fig2"]
    assert per["ok"] and all(p["ran"] for p in per["profiles"].values())
    sb = min(per["first_sinks"])
    chain = per["first_sinks"][sb]["dominators"]
    assert chain[0] == 0 and chain[-1] == sb
    # a zero counter on a dominating block is a counter fault
    dom = next(b for b in chain[1:-1] if ["block", b] in per["first_sinks"][sb]["checked"])
    kern2, _ = _fig2_kernel(tmp_path / "z", zero=("block", dom))
    per2 = pc.first_sink_path(kern2)["fig2"]
    assert not per2["ok"] and ["block", dom] in per2["profiles"]["k4"]["zero"]


def _row(fg, kern, site, *, mode="relaxed", profiled=False, raw=None, shapes=None):
    from fencecut.profkeys import key_of_site
    key = key_of_site(fg, site)
    dc = {}
    for p in kern.profiles:
        if shapes and p.shape not in shapes:
            continue
        n = p.entry_counts("fig2")[key] if raw is None else raw
        dc[p.shape] = {"raw": n, "tiles": p.tiles, "added": n, "kept": 0, "pinned": 0, "by_role": {}}
    return {"key": "synthetic/fig2_none.sm_90a", "entry": "fig2", "operation": "repair", "mode": mode,
            "added": [repr(site)], "kept": [], "removed": [], "split": [],
            "profile_id": "p" if profiled else None, "train": ["union"] if profiled else None,
            "saved": f"x/{'p' if profiled else 's'}{mode}.ptx", "dyn_cost": dc}


def _site_with_key(fg, want):
    from fencecut.profkeys import key_of_edge
    for u, v, d in fg.g.edges(data=True):
        if d["cuttable"] and key_of_edge(fg, u, v) == want:
            return site_of(fg, u, v)
    raise AssertionError(want)


def test_parse_site_roundtrip():
    for s in (Before(stmt=1933), Before(stmt=7, guard=("%p1", True)), Split(branch=2325, label="$L__BB1_27")):
        assert pc.parse_site(repr(s)) == s
    with pytest.raises(ValueError):
        pc.parse_site("__import__('os')")


@needs_fig2
def test_varying_gate(tmp_path):
    kern0, graphs = _fig2_kernel(tmp_path / "a")
    fg = graphs[0]
    site = _site_with_key(fg, ("block", 12))               # thread 0's TMA-load block
    slot = kern0.cmap.by_entry["fig2"][("block", 12)]
    kern, _ = _fig2_kernel(tmp_path / "b", varying={4: [slot]})
    kernels = {kern.key: kern}
    good = _row(fg, kern, site)
    g = pc.varying_gate([good], kernels)
    assert not g["ok"] and g["dyn_cost_mismatch"] == []
    assert {(h["shape"], h["slot"], h["part"]) for h in g["hits"]} == {("k4", slot, "added")}
    other = _row(fg, kern, _site_with_key(fg, ("block", 17)))
    assert pc.varying_gate([other], kernels)["ok"]
    bad = _row(fg, kern, site, raw=1)
    assert len(pc.varying_gate([bad], kernels)["dyn_cost_mismatch"]) == 3
    # the dynamic tables mark a cost on a varying slot
    sanity = {}
    res = dyn.analyse([good], sanity, {}, {(id(good), "k4")})
    assert res["main"][good["key"]]["k4"].get("static relaxed varies") is True
    assert "static relaxed varies" not in res["main"][good["key"]]["k0"]
    res["varying_gate"] = {k: g[k] for k in ("ok", "rows_checked", "hits", "dyn_cost_mismatch")}
    md = dyn.markdown({**res, "sanity": {}, "spearman": {}, "out_of_sample": {}})
    assert "(varies)" in md and "Varying-slot gate" in md


@needs_fig2
def test_dynamic_fits_and_break_even(tmp_path):
    ks = (0, 4, 16, 32, 64, (63, 32))                       # N = 63 separates a from c*N
    kern, graphs = _fig2_kernel(tmp_path, ks=ks)
    fg = graphs[0]
    # static relaxed: 2N per CTA (thread 0's TMA-load and store blocks 12 and 24, N each);
    # profiled: 4 + 4k per CTA (the entry block 0, 4 warps, and the rare store block 17, 4k)
    rows = []
    for b in (12, 24):
        rows.append(_row(fg, kern, _site_with_key(fg, ("block", b))))
    for b in (0, 17):
        rows.append(_row(fg, kern, _site_with_key(fg, ("block", b)), profiled=True))
    # dynamic.collect sums the rows of one column per shape, as it sums a kernel's entries
    data = dyn.collect(rows)
    assert data[rows[0]["key"]]["static relaxed"]["k4"]["raw"] == 2 * 64 * 64
    fits = pc.dynamic_fits(rows, {kern.key: kern})
    m = fits[rows[0]["key"]]["relaxed"]
    assert not m["same_as_static"]
    assert m["static"]["exact"] and m["static"]["coef"] == {"a": "0", "b": "0", "c": "2"}
    assert m["profiled"]["exact"] and m["profiled"]["coef"] == {"a": "4", "b": "4", "c": "0"}
    assert m["break_even"]["x"] == "31" and m["break_even"]["cheaper_below"] == "profiled"
    assert "## 6" not in pc.fits_markdown(fits) and "31" in pc.fits_markdown(fits)


def test_break_even_persistent_and_attention():
    def form(a, b, reg):
        return {"coef": {"a": str(a), "b": str(b)}, "regressor": reg}
    sv = {"s1": {"T": 128, "C": 128, "kt": 16, "n": 16, "k": None},
          "s2": {"T": 1024, "C": 132, "kt": 1, "n": 6, "k": None}}
    be = pc.break_even(form(11, 0, "C/T"), form(12, -8, "C/T"), "persistent", sv)
    assert be["x"] == "1/8" and be["natural"] == "T/C = 8" and be["cheaper_below"] == "static"
    be = pc.break_even(form(16, 36, "C/T"), form(21, 4, "C/T"), "persistent", sv)
    assert be["x"] == "5/32" and be["natural"] == "T/C = 32/5"
    be = pc.break_even(form(17, 7, "N_CTX/64"), form(11, 6, "N_CTX/64"), "attention", sv)
    assert be["x"] == "-6" and be["cheaper_above"] == "profiled" and not be["in_range"]
    be = pc.break_even(form(4, 10, "kt"), form(16, 0, "C/T"), "persistent", sv)
    assert be["x"] == "6/5" and be["regressor"] == "kt"
    assert pc.break_even(form(1, 2, "kt"), form(1, 3, "C/T"), "persistent", sv)["x"] is None


def test_fit_form_attention_dof():
    sv = {"a": {"T": 64, "C": 64, "n": Fraction(16)}, "b": {"T": 512, "C": 512, "n": Fraction(32)},
          "c": {"T": 45, "C": 45, "n": Fraction(6)}}
    pts = [(s, v, v["C"] * (17 + 7 * v["n"])) for s, v in sv.items()]
    f = pc.fit_form("attention", 0, pts)
    assert f["exact"] and f["coef"] == {"a": "17", "b": "7"} and f["dof"] == 1
    assert f["per_unit"]["a"] == "129"


def test_main_writes_reports(tmp_path):
    """The real results, if present (offline; reads only)."""
    prof = ROOT / "results/p7-profiles"
    rows = ROOT / "results/profiled-place.jsonl"
    if not prof.exists() or not rows.exists() or not COOP.exists():
        pytest.skip("no P7 results")
    md, js = tmp_path / "c.md", tmp_path / "c.json"
    assert pc.main(["--out-md", str(md), "--out-json", str(js)]) == 0
    res = json.loads(js.read_text())
    assert res["gate"]["ok"] and res["gate"]["dyn_cost_mismatch"] == []
    assert set(res["rule3"]) >= {"cutlass/gemm_sm90_coop_c1.sm_90a"}
    v = [x for x in res["varying"] if x["kernel"] == "cutlass/gemm_sm90_coop_c1.sm_90a" and x["slot"] == 96]
    assert v and v[0]["class"] == "tile-loop exit edge" and v[0]["balance"]["deficit"] == 43
    assert "## 1. Rule 3" in md.read_text()


def test_class_gate_and_out_of_sample_on_saved_data():
    """On the saved P7 data: no GEMM output fence sits on a barrier-wait probe/retry key or a
    tile-loop exit edge (listed as varying or not), and coop_c1's round-1 structural models predict
    every non-varying key at the follow-up's 8192x4096x64 profiling-copy shape."""
    import json
    import pathlib
    import pytest
    root = pathlib.Path(__file__).resolve().parents[1]
    if not (root / "results/p7-fu/cutlass/gemm_sm90_coop_c1.sm_90a.prof/MAP.json").exists():
        pytest.skip("no follow-up profiles")
    import sys
    sys.path.insert(0, str(root / "eval"))
    import p7_counters as pc
    d = root / "results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a"
    kern = pc.load_kernel(d, root / "corpus/out")
    kernels = {kern.key: kern}
    rows = [json.loads(l) for l in open(root / "results/profiled-place.jsonl")]
    rows = [r for r in rows if r["key"] == kern.key]
    gate = pc.class_gate(rows, kernels)
    assert gate["ok"] and gate["fences_checked"] > 0
    assert {u["slot"] for u in gate["unlisted_timing_keys"]} >= {112, 113, 114}
    r3 = {kern.key: pc.rule3_gemm(kern)}
    oos = pc.out_of_sample(r3, kernels, root / "results/p7-fu")[kern.key]
    by = {r["shape"]: r for r in oos}
    assert by["8192x4096x64"]["exact"] == by["8192x4096x64"]["of"] == 145
    assert {m["slot"] for m in by["8192x8192x256"]["misses"]} == {112, 113, 114, 116, 117, 123}
