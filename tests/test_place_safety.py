"""Regression tests for the placer's optimize safety loop and its output checks (P4, advisor
reviews of 2026-12-04 in `personal/p4-plan.md`): defects A-E, the earlier fixes (E2b, E3b, E4b,
E15), and one documented at-use limit. Written tests-first against the behaviour after the fixes.

Sources: the advisor's repro scripts r1b, r2, r4, r5/r10, r14, r15, r16, r18, e2b, e4b, e15. The
snippet kernels are rebuilt here from their lines (the kernel builder and the statements are
copied from tests/test_place.py, not imported). The fuzz kernels were generated once and saved
under tests/data/place/safety/; they are inputs, never regenerated here:

    file                 generator (advisor scratch scripts)            seed   used by
    fuzz4_seed5.ptx      fuzz4.text_of(5)   (fuzz4.Gen, built on fuzz2)  5      r10 / r5, r2 (c)
    fuzz4_seed87.ptx     fuzz4.text_of(87)                               87     r15
    fuzz4_seed210.ptx    fuzz4.text_of(210)                              210    r14 "210 4"
    fuzz5_seed9.ptx      fuzz5.text_of(9)   (fuzz4.Gen + cluster atoms)  9      r14 "9 5"

    text_of(seed) = test_place.kernel(Gen(random.Random(seed)).block(0) + ["ret;"])
    (fuzz5 prepends two `mapa.shared::cluster` lines to the generated block.)

Every EntryResult produced here also goes through `invariants` (accounting, D4.4/D9).
"""
import copy
import pathlib
import re
import time

import pytest

from fencecut import graph, place, placecheck, sites
from fencecut.check import check
from fencecut.classify import module_symbols
from fencecut.ptx import parse

DATA = pathlib.Path(__file__).resolve().parent / "data" / "place" / "safety"

# ---- snippet kernels (copied from tests/test_place.py)

HEAD = """\
\t.reg .pred %p<16>;
\t.reg .b32 %r<32>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
\t.reg .b16 %rs<4>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 8 .b64 bar;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tmov.u32 %r5, 0;
\tmov.u32 %r9, 0;
\tsetp.eq.u32 %p1, %r1, 0;
\tsetp.ne.u32 %p2, %r1, 1;
"""


def kernel(lines, target="sm_90a", ntid=128, version="9.5"):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version {version}\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f".reqntid {ntid}\n"
            f"{{\n{HEAD}{body}}}\n")


ST = "st.shared.u32 [%r2], %r1;"
ST_INNER = "st.shared.u32 [%r2+4], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
FENCE = "fence.proxy.async.shared::cta;"
ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
BAR = "bar.sync 0;"
WGMMA_FENCE = "wgmma.fence.sync.aligned;"
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
DESCS = ["add.s32 %r8, %r2, 0;", "mov.b64 %rd3, {%r8, %r4};", "mov.b64 %rd4, {%r8, %r4};"]
PAD = ["add.u32 %r11, %r11, 1;", "add.u32 %r12, %r12, 1;", "add.u32 %r13, %r13, 1;"]
GROUP_END = ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;"]
STREL = "st.release.shared.u32 [%r2+8], %r1;"
LDACQ = "ld.acquire.shared.u32 %r6, [%r2+8];"
WAITG = "cp.async.bulk.wait_group 0;"


def wait(label):
    return [f"{label}:", "mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], 0;", f"@!%p3 bra {label};"]


def loop_back(label, counter="%r5"):
    return [f"add.u32 {counter}, {counter}, 1;", f"setp.lt.u32 %p4, {counter}, 4;", f"@%p4 bra {label};"]


FENCE_RE = re.compile(r"^(@!?%\w+\s+)?fence\.proxy\.async\.shared::cta;$")


def code_lines(text):
    out = []
    for l in text.splitlines():
        t = l.strip()
        if not t or t.startswith("//") or (t.startswith("/*") and t.endswith("*/")):
            continue
        out.append(t)
    return out


def between(text, a, b):
    """Live fence lines strictly between the first `a` and the first `b` after it."""
    lines = code_lines(text)
    i = lines.index(a)
    j = lines.index(b, i + 1)
    return [t for t in lines[i + 1:j] if FENCE_RE.match(t)]


def n_fences(text):
    return sum(1 for t in code_lines(text) if FENCE_RE.match(t))


def graphs_of(mod):
    sym = module_symbols(mod)
    return [graph.build_graph(mod, f, (set(sym[0]), set(sym[1]))) for f in mod.entries()]


def input_graph(text):
    (fg,) = graphs_of(parse(text))
    return fg


def at(fg, stmt, nth=0):
    """Instruction index (fg.classified.instrs) of the nth instruction whose text is `stmt`."""
    want = stmt.rstrip(";").strip()
    return [k for k, s in enumerate(fg.classified.instrs) if s.text.strip() == want][nth]


def fuzz(name):
    return (DATA / f"{name}.ptx").read_text()


# ---- accounting invariants (item 8), on every result of this file

def invariants(res):
    assert res.fences == len(res.added) + len(res.kept), (res.fences, res.added, res.kept)
    assert sum(res.by_role.values()) == res.cost, (res.by_role, res.cost)
    if res.lower_bound is not None:
        objective = res.fences if res.mode == "unweighted" else res.cost
        assert res.lower_bound <= objective, (res.lower_bound, objective)
        assert res.exact == (objective == res.lower_bound), (res.exact, objective, res.lower_bound)


def placed(text, mode, operation="repair", verify=True, **options):
    """(output text, the one EntryResult, placecheck.verify's verdict or None)."""
    mod = parse(text)
    out, results = place.place_module(mod, graphs_of(mod), mode, operation, **options)
    (res,) = results
    invariants(res)
    ok = placecheck.verify(text, out, [res], mode, operation) if verify else None
    return out, res, ok


def checks_of(res):
    """The failed checks, for assertion messages."""
    return {k: v for k, v in res.checks.items() if isinstance(v, dict) and not v.get("ok", True)}


def safety_rounds(res):
    """K of the note 'optimize safety: K re-solve(s); ...' (0 when no such note)."""
    ks = [int(m.group(1)) for n in res.notes for m in [re.match(r"optimize safety: (\d+) re-solve", n)] if m]
    return max(ks, default=0)


# ---- 1. defect A (r18): an event between wgmma.fence and the W1-unmarked MMA

def unmarked_kernel(extra):
    return kernel([ST, BAR, "@%p1 bra SKIP;", WGMMA_FENCE, *extra, "SKIP:", *DESCS, WGMMA,
                   *GROUP_END, "ret;"])


UNMARKED = {"no-event": [], "bar.sync-1": ["bar.sync 1;"], "ld.shared": [LD]}
A_CASES = [(n, "relaxed", "repair") for n in UNMARKED] + [(n, "relaxed", "optimize") for n in UNMARKED] \
    + [(n, m, "repair") for n in UNMARKED for m in ("strict", "defensive")]


@pytest.mark.parametrize("name,mode,operation", A_CASES)
def test_unmarked_mma_no_fence_between_marker_and_mma(name, mode, operation):
    """r18: `@%p1 bra SKIP` jumps around wgmma.fence, so the MMA is W1-unmarked; (a) `bar.sync 1`
    or (b) `ld.shared` right after the marker must not switch the D6 rule off. Before the fix the
    corridor stopped at the event and relaxed put a fence in SKIP's block, between the marker and
    the MMA. What reaches the marker is fenced before it (in(marker) is a commodity end), and no
    fence sits in the event-free corridor after the marker.

    One exception, by design (coordinator, 2026-12-04): defensive's issuer leg from `bar.sync 1`,
    an acquire inside the span, can only be fenced after it, in SKIP's block before the MMA. Under
    W1 that leg cannot be ordered (the issue point on the marker path is the marker, before the
    acquire), but the checker (the spec) credits the fence, and SKIP's block is also on the
    marker-free path; forbidding it would make a pair the checker can close residue (finding 4)."""
    text = unmarked_kernel(UNMARKED[name])
    out, res, ok = placed(text, mode, operation)
    span = out[out.index(WGMMA_FENCE):out.index("wgmma.commit")]
    assert between(out, ST, WGMMA_FENCE), span            # the pre-marker store is cut before it
    if name == "bar.sync-1" and mode == "defensive":
        assert between(out, WGMMA_FENCE, "bar.sync 1;") == [], span
    else:
        assert between(out, WGMMA_FENCE, WGMMA) == [], span
    if mode == "relaxed":
        assert any("unmarked MMA sink" in n for n in res.notes), res.notes
    assert res.checks["rerun"]["ok"], res.checks["rerun"]
    assert ok, checks_of(res)


# ---- 2. defect C (r1b, r2 (a)): the defensive output check must not excuse an open issuer leg

LOOP = kernel(["L:", BAR, *PAD, WGMMA_FENCE, ST_INNER, *DESCS, WGMMA, *GROUP_END, *loop_back("L"), "ret;"])


def test_defensive_places_accessor_and_issuer_fences():
    """r1b: the store inside the wgmma group reaches the next iteration's MMA through bar.sync;
    defensive fences both legs (before bar.sync, and after it before the group), and its own
    output passes every check."""
    out, res, ok = placed(LOOP, "defensive")
    assert len(res.added) == 2
    assert res.by_role["accessor"] > 0 and res.by_role["issuer"] > 0, res.by_role
    assert ok, checks_of(res)


def _with_only(fg, res, before_bar):
    """The input with one of the placer's two fences: the one right before bar.sync (accessor) or
    the other one (issuer side)."""
    for s in res.added:
        text = sites.apply(fg, [s])
        lines = code_lines(text)
        i = lines.index(BAR)
        if bool(FENCE_RE.match(lines[i - 1])) == before_bar:
            return text
    raise AssertionError("no such fence")


@pytest.mark.parametrize("before_bar", [True, False], ids=["only-accessor", "only-issuer"])
def test_defensive_rerun_rejects_a_half_placement(before_bar):
    """r1b: with ONLY the accessor fence (before bar.sync) the issuer leg bar.sync -> wgmma is still
    open and cuttable; the rerun used to excuse it because (inner store, wgmma) is a Relaxed /
    same-thread residue pair. r2 (a): only the issuer-side fence (already rejected)."""
    fg = input_graph(LOOP)
    _, (res,) = place.place_module(parse(LOOP), [fg], "defensive", "repair")
    invariants(res)
    half = _with_only(fg, res, before_bar)
    assert n_fences(half) == 1
    fake = copy.copy(res)
    fake.checks = {}
    placecheck.rerun(LOOP, half, [fake], "defensive", "repair")
    r = fake.checks["rerun"]
    assert not r["ok"] and r["left"] >= 1, r


# ---- 3. defect D (r4): `forbidden` sees a fence put inside a spin loop or an mma group

SPIN = kernel([ST, ARRIVE, *wait("WAIT"), TMA_STORE, "ret;"])
GROUP = kernel([ST, BAR, WGMMA_FENCE, *DESCS, WGMMA, *GROUP_END, "ret;"])
BROKEN = {
    "spin-loop": (SPIN, "\tmbarrier.try_wait", "\tfence.proxy.async.shared::cta;\n\tmbarrier.try_wait"),
    "mma-group": (GROUP, "\twgmma.mma_async", "\tfence.proxy.async.shared::cta;\n\twgmma.mma_async"),
}


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_forbidden_check_sees_a_fence_in_a_spin_loop_or_mma_group(name):
    """r4: a hand-broken output with a fence inside the try_wait / `@!p bra` spin loop (defect D:
    the check used to see no forbidden edge there) or inside the wgmma group."""
    text, old, new = BROKEN[name]
    bad = text.replace(old, new)
    assert bad != text
    out, res, ok = placed(text, "relaxed")
    assert ok and res.checks["forbidden"]["ok"], checks_of(res)       # the placer's own output
    fake = copy.copy(res)
    fake.checks = {}
    placecheck.rerun(text, bad, [fake], "relaxed", "repair")
    assert fake.checks["forbidden"]["ok"] is False, fake.checks["forbidden"]


# ---- 4. defect B (r16, r5/r10): the safety loop's pin choice

def test_independent_routes_need_few_safety_rounds():
    """r16, N = 10: ten (TMA store; wait_group; ld; bar.sync; fence; st) blocks, each fence guarding
    its own async->generic route. Pinning one fence per round took 9 re-solves; the fix must need
    at most 2, and the whole call must stay well under 10 s."""
    lines = []
    for _ in range(10):
        lines += [TMA_STORE, WAITG, LD, BAR, FENCE, ST]
    text = kernel(lines + ["ret;"])
    t0 = time.perf_counter()
    out, res, ok = placed(text, "relaxed", "optimize")
    wall = time.perf_counter() - t0
    assert ok, checks_of(res)
    assert safety_rounds(res) <= 2, res.notes
    assert wall < 10, wall


# The old greedy pin (routes in G) gave strict 464 / relaxed 422 on fuzz4 seed 5; the advisor's
# better pick (routes still open in H of the after-graph, r5.py's pick_h) gave 275 / 233. The
# bounds below come from that measurement (advisor review 2026-12-04, r10.py 5, milp_time 3.0).
SEED5_BOUND = {"strict": 300, "relaxed": 260}


@pytest.mark.parametrize("mode", sorted(SEED5_BOUND))
def test_fuzz4_seed5_optimize_beats_the_greedy_pins(mode):
    text = fuzz("fuzz4_seed5")
    out, res, ok = placed(text, mode, "optimize", milp_time=3.0)
    assert ok, checks_of(res)
    assert res.cost <= SEED5_BOUND[mode], (res.cost, res.notes)


# ---- 5. defect E: accounting of the safety loop's results

def test_safety_kept_fence_counts_under_its_real_role():
    """r2 (b): the clean snippet (accessor fence; bar.sync; issuer fence; TMA store), strict
    optimize, with the accessor fence pinned as the safety loop would pin it: it is kept, and its
    cost goes to by_role['accessor'], not 'other'."""
    text = kernel([ST, FENCE, BAR, FENCE, TMA_STORE, "ret;"])
    fg = input_graph(text)
    first = fg.fences[0].instr
    assert first == at(fg, FENCE, 0)
    res, _ = place.place_entry(fg, "strict", "optimize", pins={first: place.ROUTE_PIN})
    assert first in res.kept
    assert place.ROUTE_PIN not in res.pinned.values()
    assert res.by_role["other"] == 0, res.by_role
    assert res.by_role["accessor"] == res.cost == 4, res.by_role
    # last: with the pin given at round 0 the bound is the pinned problem's, so `exact` must be
    # recomputed once the forced fence is added to cost (lower_bound <= cost, exact == (cost == lb))
    invariants(res)


def test_time_s_covers_every_safety_round():
    """r2 (c): fuzz4 seed 5 relaxed optimize needs safety re-solves; time_s used to be the last
    round's time only (0.06 s of 2.4 s wall)."""
    fg = input_graph(fuzz("fuzz4_seed5"))
    t0 = time.perf_counter()
    res, _ = place.place_entry(fg, "relaxed", "optimize")
    wall = time.perf_counter() - t0
    invariants(res)
    assert any(n.startswith("optimize safety") or "beats the pinned" in n for n in res.notes), res.notes
    assert res.time_s >= 0.8 * wall, (res.time_s, wall)


def test_strict_adopted_for_relaxed_has_consistent_notes():
    """r15, fuzz4 seed 87: relaxed optimize after the safety pins costs more than the strict
    placement, which is adopted. The 'optimize safety: ... kept {...}' note must not name fences
    the adopted result removes."""
    text = fuzz("fuzz4_seed87")
    out, res, ok = placed(text, "relaxed", "optimize", milp_time=3.0)
    assert ok, checks_of(res)
    assert any(re.search(r"the strict placement \(\d+\) beats the pinned one \(\d+\)", n)
               for n in res.notes), res.notes
    for n in res.notes:
        if n.startswith("optimize safety"):
            named = [int(x) for x in re.findall(r"(?<![\w.])(\d+)\s*:", n)]
            assert set(named) <= set(res.kept), (n, res.kept, res.removed)


# ---- 6. the earlier fixes (E2b, E3b, E4b, E15)

def test_e2b_optimize_keeps_a_fence_in_the_unmarked_span():
    """E2b A: the shipped fence sits between wgmma.fence and a W1-unmarked MMA, where the placer
    may not put one back: optimize must keep it (relaxed and at-use) and verify."""
    text = kernel([BAR, "@%p1 bra SKIP;", WGMMA_FENCE, "SKIP:", ST, FENCE, *DESCS, WGMMA,
                   *GROUP_END, "ret;"])
    for mode in ("relaxed", "at-use"):
        out, res, ok = placed(text, mode, "optimize")
        assert ok, (mode, checks_of(res))
        assert res.removed == [] and n_fences(out) == 1, (mode, res.removed, res.kept)


def test_e3b_no_predicated_pins_the_predicated_fence():
    """E3b: `@%p1 st; @%p1 fence; @%p1 TMA store` with --no-predicated: the fence's only sites are
    guarded, so optimize pins it ('site not placeable') instead of removing it."""
    text = kernel([BAR, "@%p1 " + ST, "@%p1 " + FENCE, "@%p1 " + TMA_STORE, "ret;"])
    fg = input_graph(text)
    out, res, ok = placed(text, "relaxed", "optimize", no_predicated=True)
    assert ok, checks_of(res)
    assert res.pinned.get(fg.fences[0].instr) == place.UNPLACEABLE_PIN, res.pinned
    assert res.removed == [] and n_fences(out) == 1


def test_e4b_merged_handoff_stays_open():
    """E4b: st; st.release; ld.acquire; fence; TMA store: the Strict hand-off merges the store and
    the release itself; it stays open because the store is open (one open finding)."""
    text = kernel([ST, STREL, LDACQ, FENCE, TMA_STORE, "ret;"])
    rep = check(input_graph(text), address=False, explain=False)
    assert len(placecheck.open_findings(rep, ("strict",))) == 1
    assert len(placecheck.open_findings(rep, ("relaxed",))) == 0


def test_e15_strict_closes_the_inner_store_to_tma_store_route():
    """E15: the inner store of a wgmma group, arrive; thread 0 waits and issues a TMA store. Strict
    repair fences the issuer after the wait; the residue is only the no-site pairs inside the
    group."""
    text = kernel(["@%p1 bra ISSUE;", WGMMA_FENCE, ST_INNER, ARRIVE, *DESCS, WGMMA, *GROUP_END, "ret;",
                   "ISSUE:", *wait("WAIT"), TMA_STORE, "ret;"])
    fg = input_graph(text)
    out, res, ok = placed(text, "strict")
    assert ok, checks_of(res)
    assert res.cost == 1 and res.exact, (res.cost, res.exact, res.lower_bound)
    # residue: only pairs with no site between them, inside the group: (inner store, its own MMA)
    # and, for Strict, (inner store, the arrive it hands off through); never the TMA store route
    no_site = {(at(fg, ST_INNER), at(fg, WGMMA)), (at(fg, ST_INNER), at(fg, ARRIVE))}
    assert (at(fg, ST_INNER), at(fg, WGMMA)) in res.residue and set(res.residue) <= no_site, res.residue
    lines = code_lines(out)
    assert FENCE_RE.match(lines[lines.index(TMA_STORE) - 1])


# ---- 7. KNOWN LIMIT (documented, not a defect to fix): at-use and `@p bar.sync; @p TMA`

@pytest.mark.parametrize("name", ["fuzz4_seed210", "fuzz5_seed9"])
def test_known_limit_at_use_cannot_fence_after_a_predicated_barrier(name):
    """KNOWN LIMIT of the at-use baseline (r14): with --no-predicated, a source reaches
    `@%p1 bar.sync 0; @%p1 TMA load` through the barrier hub with no site after it in the issuing
    thread. at-use fences only in the issuing thread, so it notes 'unrepaired' and the rerun
    honestly reports the pair open; the min-cut modes close it on the writer side (relaxed
    verifies)."""
    text = fuzz(name)
    out, res, ok = placed(text, "at-use", "repair", no_predicated=True)
    assert any(n.startswith("unrepaired") for n in res.notes), res.notes
    assert not ok and res.checks["rerun"]["left_relaxed"] >= 1, res.checks["rerun"]
    out, res, ok = placed(text, "relaxed", "repair", no_predicated=True)
    assert ok, checks_of(res)
